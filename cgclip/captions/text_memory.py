"""Identity text memory M_T. Training venv.
CLI wrapper: `scripts/build_text_memory.py` (calls `main`)."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import sys
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from cgclip.captions.prompts import ID_TEXT_TEMPLATE, id_text
from cgclip.captions.select_frames import relative_frame
from cgclip.clip.load import build_text
from cgclip.clip.tokenizer import tokenize, tokenize_with_suffix
from cgclip.config import ClipConfig
from cgclip.types import DatasetIndex

LOG = logging.getLogger("cgclip.captions.text_memory")

TEXTMEM_FORMAT = "cgclip-textmem/1"
MODES = ("caption", "caption_idtext", "idtext")
UNIT_NORM_TOL = 1e-4
TEXTMEM_KEYS = {
    "format",
    "memory",
    "pids",
    "num_texts",
    "mode",
    "dataset",
    "split_id",
    "index_sha256",
    "clip_sha256",
    "captions_sha256",
    "paraphrases_sha256",
    "id_text_template",
}


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _frame_labels(index: DatasetIndex) -> dict[str, int]:
    """Relative train frame path -> train label (position of its pid in index.train_pids)."""

    label_of_pid = {pid: i for i, pid in enumerate(index.train_pids)}
    labels: dict[str, int] = {}
    for t in index.train:
        for frame in t.frames:
            rel = relative_frame(index, frame)
            label = label_of_pid[t.pid]
            if labels.setdefault(rel, label) != label:
                raise ValueError(f"frame {rel!r} belongs to train labels {labels[rel]} and {label}")
    return labels


def _collect_texts(
    path: str, text_key: str, unique_key: tuple[str, ...], frame_labels: dict[str, int], texts: list[list[str]]
) -> None:
    """Append the ok texts of a captions / paraphrases JSONL to texts[label], mapping by IMAGE PATH through the index
    (the JSONL's own pid / label fields are ignored). Images that are not train frames of the index are skipped."""

    seen: set[tuple] = set()
    used = skipped = failed = 0
    for i, rec in enumerate(_read_jsonl(path)):
        key = tuple(rec[k] for k in unique_key)
        if key in seen:
            raise ValueError(f"{path} record {i + 1}: duplicate {unique_key} = {key}")
        seen.add(key)
        if not rec["ok"]:
            failed += 1
            continue
        label = frame_labels.get(rec["image"])
        if label is None:
            skipped += 1
            continue
        texts[label].append(rec[text_key])
        used += 1
    LOG.info(
        "%s: %d texts used, %d skipped (image not a train frame of the index), %d ok=false", path, used, skipped, failed
    )


def _clip_provenance(clip_cfg: ClipConfig) -> str:
    if clip_cfg.random_init:
        return "random_init"
    if clip_cfg.weights_sha256 is None:
        raise ValueError("clip_cfg.weights_sha256 is null: the text memory must record which CLIP weights built it")
    return clip_cfg.weights_sha256


def build_text_memory(
    index: DatasetIndex,
    captions_jsonl: Optional[str],
    paraphrases_jsonl: Optional[str],
    mode: str,
    clip_cfg: ClipConfig,
    device: str,
    batch_size: int = 256,
) -> dict:
    """Text memory dict for the train identities of `index`.
    Texts per label: "caption" -> every ok caption (+ ok paraphrase) whose image is a train frame of that label;
    "caption_idtext" -> the same texts, each tokenised with the ID sentence of label+1 protected from truncation;
    "idtext" -> exactly one text per label, the ID sentence alone (no captions / paraphrases allowed).
    Encoding: frozen `build_text(clip_cfg)` in eval / no_grad (fp32 on CPU, bf16 autocast on CUDA), eos_proj
    (n, E) -> L2 per text -> mean per label -> L2. Returns memory (Y, E) float32 on CPU.
    Raises ValueError on an unknown mode, inconsistent inputs, or a label with zero texts."""

    if mode not in MODES:
        raise ValueError(f"unknown text memory mode {mode!r}; expected one of {MODES}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    clip_sha256 = _clip_provenance(clip_cfg)
    num_ids = index.num_classes
    if num_ids == 0:
        raise ValueError(f"{index.dataset}: index has no train identities")
    if mode == "idtext":
        if captions_jsonl is not None or paraphrases_jsonl is not None:
            raise ValueError("mode 'idtext' uses the ID sentence alone; do not pass captions / paraphrases")
        texts = [[id_text(label)] for label in range(num_ids)]
    else:
        if captions_jsonl is None:
            raise ValueError(f"mode {mode!r} needs a captions JSONL")
        frame_labels = _frame_labels(index)
        texts = [[] for _ in range(num_ids)]
        _collect_texts(captions_jsonl, "caption", ("image",), frame_labels, texts)
        if paraphrases_jsonl is not None:
            _collect_texts(paraphrases_jsonl, "paraphrase", ("image", "k"), frame_labels, texts)
        empty = [index.train_pids[y] for y in range(num_ids) if not texts[y]]
        if empty:
            raise ValueError(f"{len(empty)} / {num_ids} train identities have no ok caption, e.g. pids {empty[:20]}")

    # Flat (label, text) list; tokenisation happens per batch.
    items = [(label, text) for label in range(num_ids) for text in texts[label]]
    model = build_text(clip_cfg).to(device).eval()
    use_cuda = torch.device(device).type == "cuda"
    sums = torch.zeros(num_ids, clip_cfg.embed_dim, dtype=torch.float64)
    with torch.no_grad():
        for b0 in range(0, len(items), batch_size):
            batch = items[b0 : b0 + batch_size]
            if mode == "caption_idtext":
                tokens = torch.stack(
                    [tokenize_with_suffix(text, id_text(label), clip_cfg.context_length) for label, text in batch]
                )
            else:
                tokens = tokenize([text for _, text in batch], clip_cfg.context_length)
            with torch.autocast(device_type="cuda" if use_cuda else "cpu", dtype=torch.bfloat16, enabled=use_cuda):
                _, eos_proj = model(tokens.to(device))
            feats = F.normalize(eos_proj.float(), dim=-1).cpu().double()
            labels = torch.tensor([label for label, _ in batch], dtype=torch.long)
            sums.index_add_(0, labels, feats)
    num_texts = torch.tensor([len(t) for t in texts], dtype=torch.long)
    memory = F.normalize((sums / num_texts.unsqueeze(1).double()).float(), dim=-1)
    LOG.info(
        "text memory %s: Y=%d E=%d texts=%d (per id min %d / mean %.1f / max %d)",
        mode,
        num_ids,
        memory.shape[1],
        len(items),
        int(num_texts.min()),
        float(num_texts.double().mean()),
        int(num_texts.max()),
    )
    return {
        "format": TEXTMEM_FORMAT,
        "memory": memory,
        "pids": list(index.train_pids),
        "num_texts": num_texts,
        "mode": mode,
        "dataset": index.dataset,
        "split_id": index.split_id,
        "index_sha256": index.content_sha256(),
        "clip_sha256": clip_sha256,
        "captions_sha256": file_sha256(captions_jsonl) if captions_jsonl is not None else None,
        "paraphrases_sha256": file_sha256(paraphrases_jsonl) if paraphrases_jsonl is not None else None,
        "id_text_template": None if mode == "caption" else ID_TEXT_TEMPLATE,
    }


def save_text_memory(text_memory: dict, path: str) -> None:
    """torch.save atomically (tmp file + os.replace). FileExistsError if `path` exists (runs record its sha256)."""

    if os.path.exists(path):
        raise FileExistsError(f"{path} exists; delete it explicitly to rebuild the text memory")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(text_memory, tmp)
    os.replace(tmp, path)


def load_text_memory(path: str, index: DatasetIndex) -> torch.Tensor:
    """Rows of the text memory file at `path` for `index.train_pids`, in that order -> (Y, E) float32.
    Selection is by pid key, so an identity-subsampled index (data.id_fraction) gets its own rows.
    KeyError listing missing pids; ValueError on a wrong format, another dataset or split, duplicate pids, a shape
    mismatch or non-unit rows."""

    d = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(d, dict) or d.get("format") != TEXTMEM_FORMAT:
        got = d.get("format") if isinstance(d, dict) else type(d).__name__
        raise ValueError(f"{path}: format {got!r} != {TEXTMEM_FORMAT!r}")
    if set(d) != TEXTMEM_KEYS:
        raise ValueError(f"{path}: keys {sorted(d)} != {sorted(TEXTMEM_KEYS)}")
    if (d["dataset"], d["split_id"]) != (index.dataset, index.split_id):
        raise ValueError(
            f"{path}: built for {d['dataset']} split {d['split_id']}, not {index.dataset} split {index.split_id}"
        )
    train_pids = index.train_pids
    pids, memory = d["pids"], d["memory"]
    row_of = {pid: i for i, pid in enumerate(pids)}
    if len(row_of) != len(pids):
        raise ValueError(f"{path}: duplicate pids in the text memory")
    if memory.ndim != 2 or memory.shape[0] != len(pids):
        raise ValueError(f"{path}: memory shape {tuple(memory.shape)} does not match {len(pids)} pids")
    missing = [pid for pid in train_pids if pid not in row_of]
    if missing:
        raise KeyError(
            f"{path}: {len(missing)} train pids missing from the text memory: {missing[:20]}"
            f"{' ...' if len(missing) > 20 else ''}"
        )
    rows = memory[torch.tensor([row_of[pid] for pid in train_pids], dtype=torch.long)].float().contiguous()
    norms = rows.norm(dim=1)
    bad = (norms - 1).abs() > UNIT_NORM_TOL
    if bad.any():
        i = int(bad.nonzero()[0])
        raise ValueError(f"{path}: row for pid {train_pids[i]!r} has norm {float(norms[i]):.6f} (expected unit rows)")
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scripts/build_text_memory.py", description="Build an identity text memory.")
    p.add_argument("--index", required=True, help="dataset index JSON whose train identities get one row each")
    p.add_argument("--captions", default=None, help="captions JSONL (required unless --mode idtext)")
    p.add_argument("--paraphrases", default=None, help="paraphrases JSONL (optional; caption modes only)")
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--out", required=True, help="output .pt (must not exist)")
    p.add_argument(
        "--clip-weights",
        default=None,
        help="OpenAI ViT-B-16.pt (default: ClipConfig.weights_path); its sha256 must equal ClipConfig.weights_sha256",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=256)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    if os.path.exists(args.out):
        raise FileExistsError(f"{args.out} exists; delete it explicitly to rebuild the text memory")
    clip_cfg = ClipConfig()
    if args.clip_weights is not None:
        clip_cfg = dataclasses.replace(clip_cfg, weights_path=args.clip_weights)
    index = DatasetIndex.load(args.index)
    text_memory = build_text_memory(
        index, args.captions, args.paraphrases, args.mode, clip_cfg, args.device, args.batch_size
    )
    save_text_memory(text_memory, args.out)
    LOG.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
