"""Training loop: setup, per-epoch train / eval / checkpoint, final evaluation and export."""

from __future__ import annotations

import json
import logging
import math
import os
import random
import time
from typing import Optional

import numpy as np
import torch

from cgclip.captions.text_memory import load_text_memory
from cgclip.config import Config, config_to_dict, expand_path, run_dir, save_config, text_memory_path
from cgclip.data.build import build_train_loader
from cgclip.engine.checkpoint import (
    config_diff_for_resume,
    load_init_weights,
    read_training_checkpoint,
    restore_training_state,
    save_training_checkpoint,
    strip_to_model_only,
)
from cgclip.engine.logging import MetricsWriter, environment_info, file_sha256, setup_logger, write_json
from cgclip.engine.memory_init import compute_or_load_image_memory, extract_image_memory
from cgclip.engine.optim import WarmupMultiStepLR, build_optimizer
from cgclip.eval.evaluate import evaluate
from cgclip.export.inference import export_inference_model
from cgclip.losses.total import CGCLIPLoss
from cgclip.model.cgclip import CGCLIP
from cgclip.types import DatasetIndex

log = logging.getLogger(__name__)

EVAL_RECORD_KEYS = ("mode", "feat", "mAP", "R1", "R5", "R10", "R20", "num_query_valid", "per_feat")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Trainer:
    """`Trainer(cfg, resume).fit()` trains one run into `run_dir(cfg)`; returns the final metrics."""

    def __init__(self, cfg: Config, resume: Optional[str] = None) -> None:
        self.cfg = cfg
        self.resume = resume
        self.run_dir = run_dir(cfg)
        self.device = torch.device(cfg.run.device)
        self.is_setup = False

    def setup(self) -> None:
        cfg = self.cfg
        if self.resume is None and os.path.exists(self.run_dir):
            raise FileExistsError(f"run directory {self.run_dir} already exists (pass --resume to continue it)")
        ckpt = None
        if self.resume is not None:
            ckpt = read_training_checkpoint(self.resume)
            if not ckpt["resumable"]:
                raise ValueError(f"--resume {self.resume} is a model-only checkpoint (resumable: false)")
            changed = config_diff_for_resume(ckpt["config"], config_to_dict(cfg))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"run.device={cfg.run.device!r} but CUDA is not available")
        os.makedirs(self.run_dir, exist_ok=True)
        setup_logger(os.path.join(self.run_dir, "train.log"))
        self.metrics = MetricsWriter(os.path.join(self.run_dir, "metrics.jsonl"))
        save_config(cfg, os.path.join(self.run_dir, "config.yaml"))
        log.info("run %s (resume=%s), device %s", self.run_dir, self.resume, self.device)

        seed_everything(cfg.run.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        root_override = None
        if cfg.data.root_override is not None:
            root_override = expand_path(cfg.data.root_override, cfg.data.split_id)
        index = DatasetIndex.load(expand_path(cfg.data.index_path, cfg.data.split_id), root_override=root_override)
        if index.dataset != cfg.data.name:
            raise ValueError(f"index dataset {index.dataset!r} != data.name {cfg.data.name!r}")
        self.index_sha = index.content_sha256()
        index = index.subsample_identities(cfg.data.id_fraction, cfg.data.id_fraction_seed)
        if cfg.model.sie:
            train_cams = {t.camid for t in index.train}
            untrained = sorted({t.camid for t in index.query + index.gallery} - train_cams)
            if untrained:
                raise ValueError(
                    f"model.sie=true but eval camera ids {untrained} never occur in the train split "
                    f"(train camids {sorted(train_cams)}): their SIE embeddings would stay random; "
                    f"use model.sie=false for this dataset"
                )
        self.index = index
        log.info(
            "index %s: %d train ids, %d train / %d query / %d gallery tracklets, %d cams (id_fraction %s)",
            index.dataset,
            index.num_classes,
            len(index.train),
            len(index.query),
            len(index.gallery),
            index.num_cams,
            cfg.data.id_fraction,
        )

        self.model = CGCLIP(cfg, index.num_classes, index.num_cams).to(self.device)
        tm_path = text_memory_path(cfg)
        self.textmem_sha: Optional[str] = None
        if tm_path is not None:
            self.model.set_text_memory(load_text_memory(tm_path, index).to(self.device))
            self.textmem_sha = file_sha256(tm_path)
        write_json(
            os.path.join(self.run_dir, "env.json"),
            environment_info(self.device, cfg.model.clip.weights_sha256, self.index_sha, self.textmem_sha),
        )
        if cfg.train.init_from is not None:
            init_path = expand_path(cfg.train.init_from)
            if not os.path.isfile(init_path):
                raise FileNotFoundError(f"train.init_from checkpoint not found: {init_path}")
            load_init_weights(self.model, init_path)

        self.optimizer = build_optimizer(self.model, cfg)
        oc = cfg.optim
        self.scheduler = WarmupMultiStepLR(self.optimizer, oc.milestones, oc.gamma, oc.warmup_factor, oc.warmup_epochs)
        self.loss_fn = CGCLIPLoss(cfg, index.num_classes)
        self.train_loader = build_train_loader(cfg, index)

        if ckpt is not None:
            current = {
                "index_sha256": self.index_sha,
                "text_memory_sha256": self.textmem_sha,
                "num_classes": index.num_classes,
                "num_cams": index.num_cams,
            }
            mismatched = {k: (ckpt[k], v) for k, v in current.items() if ckpt[k] != v}
            if mismatched:
                raise ValueError(f"cannot resume {self.resume}: (checkpoint, current) differ: {mismatched}")
            state = restore_training_state(ckpt, self.model, self.optimizer, self.scheduler)
            self.start_epoch = state["epoch"] + 1
            self.best = state["best"]
            log.info("resumed from %s at epoch %d (allowed config changes: %s)", self.resume, self.start_epoch, changed)
        else:
            self.start_epoch = 0
            self.best = {"score": float("-inf"), "epoch": -1}
            if self.model.image_memory is not None:
                self.model.set_image_memory(
                    compute_or_load_image_memory(self.model, index, cfg, self.device).to(self.device)
                )
        self.is_setup = True

    def fit(self) -> dict:
        """Trains epochs [start, train.epochs), then the final evaluation / export. Returns final_metrics.json."""

        if not self.is_setup:
            self.setup()
        for epoch in range(self.start_epoch, self.cfg.train.epochs):
            self.run_epoch(epoch)
        return self.finalize()

    def run_epoch(self, epoch: int) -> dict:
        """One epoch: optional memory re-init, training, scheduler step, periodic eval (+ best.pt), last.pt."""

        cfg = self.cfg
        if cfg.memory.reinit_each_epoch and epoch > 0 and self.model.image_memory is not None:
            self.model.set_image_memory(extract_image_memory(self.model, self.index, cfg, self.device).to(self.device))
        stats = self.train_one_epoch(epoch)
        self.scheduler.step()
        is_last = epoch == cfg.train.epochs - 1
        if (epoch + 1) % cfg.eval.period == 0 or is_last:
            metrics = evaluate(self.model, self.index, cfg, mode=cfg.eval.periodic_mode)
            self._log_eval(epoch, metrics)
            score = metrics["R1"] + metrics["mAP"]
            if score > self.best["score"]:
                self.best = {"score": score, "epoch": epoch}
                self._save(os.path.join(self.run_dir, "best.pt"), epoch, resumable=False)
                log.info("epoch %d: new best R1+mAP %.2f", epoch, score)
        if (epoch + 1) % cfg.train.ckpt_period == 0 or is_last:
            self._save(os.path.join(self.run_dir, "last.pt"), epoch, resumable=True)
        return stats

    def train_one_epoch(self, epoch: int) -> dict:
        """Returns {"epoch", "iters", "loss" (mean total), "iter_losses" (per-iteration totals)}."""

        cfg, model, device = self.cfg, self.model, self.device
        model.train()
        self.train_loader.sampler.set_epoch(epoch)
        amp = cfg.train.amp_dtype == "bf16" and device.type == "cuda"
        lr = cfg.optim.lr * self.scheduler.lr_factor(self.scheduler.last_epoch)
        window: dict[str, float] = {}
        window_iters, window_data_s = 0, 0.0
        window_t0 = time.perf_counter()
        iter_losses: list[float] = []
        loader_iter = iter(self.train_loader)
        it = 0
        while True:
            t_wait = time.perf_counter()
            try:
                batch = next(loader_iter)
            except StopIteration:
                break
            window_data_s += time.perf_counter() - t_wait
            images = batch["images"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            camids = batch["camids"].to(device, non_blocking=True) if cfg.model.sie else None
            T = images.shape[1]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                out = model(images, labels, camids)
            losses = self.loss_fn(out, labels, T)
            total = float(losses["total"].detach())
            if not math.isfinite(total):
                parts = {k: float(v.detach()) for k, v in losses.items()}
                raise FloatingPointError(f"non-finite loss at epoch {epoch} iter {it + 1}: {parts}")
            self.optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            model.update_image_memory(out.b.detach().float(), labels)
            self.optimizer.step()

            it += 1
            iter_losses.append(total)
            window_iters += 1
            for key in ("total", "v2m", "tri", "ce", "acc_mem", "acc_ce_b"):
                window[key] = window.get(key, 0.0) + float(losses[key].detach())
            if it % cfg.train.log_period == 0:
                elapsed = time.perf_counter() - window_t0
                record = {
                    "type": "train",
                    "epoch": epoch,
                    "iter": it,
                    "lr": lr,
                    "loss": window["total"] / window_iters,
                    **{k: window[k] / window_iters for k in ("v2m", "tri", "ce", "acc_mem", "acc_ce_b")},
                    "s_per_it": elapsed / window_iters,
                    "data_s_per_it": window_data_s / window_iters,
                    "gpu_mem_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
                }
                self.metrics.write(record)
                log.info(
                    "epoch %d iter %d lr %.3e loss %.4f v2m %.4f tri %.4f ce %.4f acc_mem %.3f acc_ce_b %.3f "
                    "%.3f s/it (data %.3f)",
                    epoch,
                    it,
                    lr,
                    record["loss"],
                    record["v2m"],
                    record["tri"],
                    record["ce"],
                    record["acc_mem"],
                    record["acc_ce_b"],
                    record["s_per_it"],
                    record["data_s_per_it"],
                )
                window, window_iters, window_data_s = {}, 0, 0.0
                window_t0 = time.perf_counter()
        if it == 0:
            raise RuntimeError(f"epoch {epoch}: the train loader yielded no batch (too few identities for P x K?)")
        mean_loss = sum(iter_losses) / it
        log.info("epoch %d done: %d iterations, mean loss %.4f", epoch, it, mean_loss)
        return {"epoch": epoch, "iters": it, "loss": mean_loss, "iter_losses": iter_losses}

    def finalize(self) -> dict:
        """Final eval (final_mode) on the LAST weights -> final_metrics.json; optional dense eval of best.pt
        (selected on test, secondary); export the inference model (folder `inference/`) from last.pt;
        rewrite last.pt model-only."""

        cfg = self.cfg
        last_epoch = cfg.train.epochs - 1
        final = dict(evaluate(self.model, self.index, cfg, mode=cfg.eval.final_mode))
        self._log_eval(last_epoch, final, kind="final")
        final["epoch"] = last_epoch
        final["selection"] = "last_epoch"
        final["split_id"] = self.index.split_id
        if cfg.eval.eval_best:
            best_path = os.path.join(self.run_dir, "best.pt")
            if not os.path.isfile(best_path):
                raise RuntimeError(f"eval.eval_best=true but {best_path} was never written")
            if self.best["epoch"] == last_epoch:
                best_metrics = {k: v for k, v in final.items() if k not in ("epoch", "selection")}
            else:
                self.model.load_state_dict(read_training_checkpoint(best_path)["model"], strict=True)
                best_metrics = dict(evaluate(self.model, self.index, cfg, mode=cfg.eval.final_mode))
                self._log_eval(self.best["epoch"], best_metrics, kind="final_best")
            final["best_checkpoint"] = {**best_metrics, "epoch": self.best["epoch"], "selected_on_test": True}
        write_json(os.path.join(self.run_dir, "final_metrics.json"), final)
        last_path = os.path.join(self.run_dir, "last.pt")
        export_inference_model(last_path, os.path.join(self.run_dir, "inference"))
        strip_to_model_only(last_path)
        done = {
            "run_dir": self.run_dir,
            "epoch": last_epoch,
            "mode": final["mode"],
            "feat": final["feat"],
            "mAP": final["mAP"],
            "R1": final["R1"],
        }
        print(f"CGCLIP_TRAIN_DONE {json.dumps(done)}", flush=True)
        return final

    def _save(self, path: str, epoch: int, resumable: bool) -> None:
        save_training_checkpoint(
            path,
            self.model,
            self.optimizer if resumable else None,
            self.scheduler if resumable else None,
            epoch,
            self.best,
            self.cfg,
            self.index_sha,
            self.textmem_sha,
            self.index.num_classes,
            self.index.num_cams,
        )

    def _log_eval(self, epoch: int, metrics: dict, kind: str = "eval") -> None:
        keys = [k for k in EVAL_RECORD_KEYS if k != "per_feat" or self.cfg.eval.log_all_feats]
        record = {"type": "eval", "kind": kind, "epoch": epoch, **{k: metrics[k] for k in keys}}
        self.metrics.write(record)
        log.info(
            "%s epoch %d (%s, feat %s): mAP %.2f R1 %.2f R5 %.2f R10 %.2f R20 %.2f (valid queries %d)",
            kind,
            epoch,
            metrics["mode"],
            metrics["feat"],
            metrics["mAP"],
            metrics["R1"],
            metrics["R5"],
            metrics["R10"],
            metrics["R20"],
            metrics["num_query_valid"],
        )
