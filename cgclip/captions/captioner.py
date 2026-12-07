"""Phi-4-multimodal image captioner. CLI: `python -m cgclip.captions.captioner`.

Runs in the caption venv: imports only cgclip.types, cgclip.data.sampling (via select_frames) and
cgclip.captions.{prompts,select_frames,postprocess}. vLLM / transformers / torch are imported inside the backend
loaders only, so the job/resume logic imports and tests without them.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from typing import Callable, Optional, Sequence

from PIL import Image

from cgclip.captions.postprocess import clean_caption
from cgclip.captions.prompts import CAPTION_PROMPTS, caption_request
from cgclip.captions.select_frames import select_caption_jobs
from cgclip.types import DatasetIndex

LOG = logging.getLogger("cgclip.captions.captioner")

MAX_FAILURE_RATE = 0.01  # exit non-zero if more than 1% of the jobs end with ok=false
MAX_MODEL_LEN = 4096
HF_BATCH = 16
_SNAPSHOT = re.compile(r"models--([^/]+)--([^/]+)/snapshots/([0-9a-f]{40})$")
_RECORD_KEYS = {"image", "pid", "label", "tid", "caption", "prompt_id", "model", "backend", "ok"}

ImageGenerator = Callable[[list[Image.Image]], list[str]]  # images -> one raw model output per image


def model_id_from_path(model_path: str) -> str:
    """'org/name@revision' from a Hugging Face snapshot dir `.../models--org--name/snapshots/<40-hex rev>`.
    ValueError for any other path (pass --model-id explicitly then)."""

    m = _SNAPSHOT.search(os.path.abspath(os.path.expanduser(model_path)))
    if m is None:
        raise ValueError(
            f"cannot derive 'org/name@revision' from model path {model_path!r} (expected a Hugging Face "
            f"snapshot dir .../models--ORG--NAME/snapshots/<revision>); pass --model-id"
        )
    return f"{m.group(1)}/{m.group(2)}@{m.group(3)}"


def read_jsonl(path: str) -> list[dict]:
    """All records of a JSONL file ([] if it does not exist). A malformed line (e.g. a line truncated by a killed
    job) raises ValueError naming the line; delete that line to resume."""

    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: malformed JSONL line ({e}); remove it to resume: {line!r}") from e
            if not isinstance(rec, dict):
                raise ValueError(f"{path}:{lineno}: expected a JSON object, got {type(rec).__name__}")
            records.append(rec)
    return records


def append_jsonl(path: str, records: Sequence[dict]) -> None:
    """Append records (one JSON object per line), flush and fsync."""

    with open(path, "a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        f.flush()
        os.fsync(f.fileno())


def exceeds_failure_rate(num_failed: int, num_total: int, what: str) -> bool:
    """Log the failure count; True iff failures exceed MAX_FAILURE_RATE of `num_total`."""

    rate = num_failed / num_total if num_total else 0.0
    LOG.info(
        "%s: %d / %d failed (%.2f%%; limit %.0f%%)", what, num_failed, num_total, 100 * rate, 100 * MAX_FAILURE_RATE
    )
    return num_failed > MAX_FAILURE_RATE * num_total


def _check_existing(
    records: list[dict], out_path: str, known_images: set[str], prompt_id: str, model_id: str, backend: str
) -> dict[str, dict]:
    done: dict[str, dict] = {}
    for i, rec in enumerate(records):
        where = f"{out_path} record {i + 1}"
        missing = _RECORD_KEYS - set(rec)
        if missing:
            raise ValueError(f"{where}: missing keys {sorted(missing)}")
        if rec["image"] in done:
            raise ValueError(f"{where}: duplicate image {rec['image']!r}")
        if rec["image"] not in known_images:
            raise ValueError(f"{where}: image {rec['image']!r} is not a caption job of this index / --per-tracklet")
        for key, want in (("prompt_id", prompt_id), ("model", model_id), ("backend", backend)):
            if rec[key] != want:
                raise ValueError(f"{where}: {key} {rec[key]!r} != this run's {want!r}; write to a new --out file")
        done[rec["image"]] = rec
    return done


def run_captioning(
    jobs: list[dict],
    root: str,
    out_path: str,
    prompt_id: str,
    model_id: str,
    backend: str,
    generate: ImageGenerator,
    chunk: int,
    limit: Optional[int] = None,
) -> tuple[int, int]:
    """Caption `jobs[:limit]` (all if None) into `out_path` (captions JSONL), resuming: images already in the
    file are skipped (existing records must belong to `jobs` and match prompt_id / model / backend). Appends and
    fsyncs once per chunk of `chunk` images. Images are read from `root/<image>` as RGB.
    Returns (num_failed, num_selected): ok=false records among the selected jobs, and the number of selected jobs."""

    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    selected = jobs if limit is None else jobs[:limit]
    done = _check_existing(read_jsonl(out_path), out_path, {j["image"] for j in jobs}, prompt_id, model_id, backend)
    pending = [j for j in selected if j["image"] not in done]
    LOG.info(
        "%d selected jobs, %d already captioned, %d pending -> %s",
        len(selected),
        len(selected) - len(pending),
        len(pending),
        out_path,
    )
    start = time.monotonic()
    for c0 in range(0, len(pending), chunk):
        batch = pending[c0 : c0 + chunk]
        images = []
        for job in batch:
            with Image.open(os.path.join(root, job["image"])) as im:
                images.append(im.convert("RGB"))
        outputs = generate(images)
        if len(outputs) != len(batch):
            raise RuntimeError(f"generator returned {len(outputs)} outputs for {len(batch)} images")
        records = []
        for job, raw in zip(batch, outputs):
            caption, error = clean_caption(raw)
            rec = {
                "image": job["image"],
                "pid": job["pid"],
                "label": job["label"],
                "tid": job["tid"],
                "caption": caption,
                "prompt_id": prompt_id,
                "model": model_id,
                "backend": backend,
                "ok": error is None,
            }
            if error is not None:
                rec["error"] = error
            records.append(rec)
            done[job["image"]] = rec
        append_jsonl(out_path, records)
        n_done = c0 + len(batch)
        elapsed = time.monotonic() - start
        LOG.info("captioned %d / %d pending (%.2f images/s)", n_done, len(pending), n_done / max(elapsed, 1e-9))
    num_failed = sum(1 for j in selected if not done[j["image"]]["ok"])
    return num_failed, len(selected)


# ----------------------------------------------------------------------------------------------- model backends


def load_vllm(model_path: str, max_num_seqs: int, gpu_mem: float, vision: bool):
    """-> (vllm.LLM, backend string). vision=True: vision LoRA enabled, 1 image per prompt; False: text-only
    (paraphrasing, no LoRA). Phi-4's HD-crop count is not configurable here: vllm 0.10.1.1 drops a `dynamic_hd`
    mm_processor_kwarg with a warning, so the processor default is used."""

    import vllm
    from vllm import LLM

    kwargs = dict(
        model=model_path,
        trust_remote_code=True,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_mem,
        dtype="bfloat16",
        seed=0,
    )
    if vision:
        kwargs.update(enable_lora=True, max_lora_rank=320, limit_mm_per_prompt={"image": 1})
    return LLM(**kwargs), f"vllm-{vllm.__version__}"


def load_hf(model_path: str):
    """-> (model on cuda in eval mode, processor, generation_config, backend string). transformers==4.48.2, sdpa
    attention (no flash-attn), bf16. The processor pads on the left for batched generation."""

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, _attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    generation_config = GenerationConfig.from_pretrained(model_path)
    return model, processor, generation_config, f"hf-transformers-{transformers.__version__}"


def hf_generate(
    model, processor, generation_config, prompts: list[str], images: Optional[list[Image.Image]], **gen_kwargs
) -> list[str]:
    """One batched `generate` call; returns the decoded new tokens (num_return_sequences outputs per prompt,
    grouped by prompt)."""

    import torch

    inputs = processor(text=prompts, images=images, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        ids = model.generate(**inputs, generation_config=generation_config, **gen_kwargs)
    ids = ids[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def make_image_generator(args: argparse.Namespace) -> tuple[ImageGenerator, str]:
    """-> (generate(images) -> raw outputs, backend string) for --backend vllm | hf."""

    prompt = caption_request(args.prompt)
    if args.backend == "vllm":
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        lora_dir = os.path.join(args.model_path, "vision-lora")
        if not os.path.isdir(lora_dir):
            raise FileNotFoundError(f"vision LoRA dir {lora_dir} not found (download the full Phi-4 snapshot)")
        llm, backend = load_vllm(args.model_path, args.max_num_seqs, args.gpu_mem, vision=True)
        params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, stop=["<|end|>"])
        lora = LoRARequest("vision", 1, lora_dir)

        def generate_vllm(images: list[Image.Image]) -> list[str]:
            requests = [{"prompt": prompt, "multi_modal_data": {"image": im}} for im in images]
            outputs = llm.generate(requests, sampling_params=params, lora_request=lora)
            return [o.outputs[0].text for o in outputs]

        return generate_vllm, backend
    if args.backend == "hf":
        model, processor, generation_config, backend = load_hf(args.model_path)

        def generate_hf(images: list[Image.Image]) -> list[str]:
            out: list[str] = []
            for b0 in range(0, len(images), HF_BATCH):
                batch = images[b0 : b0 + HF_BATCH]
                out += hf_generate(
                    model,
                    processor,
                    generation_config,
                    [prompt] * len(batch),
                    batch,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            return out

        return generate_hf, backend
    raise ValueError(f"unknown backend {args.backend!r}; expected vllm | hf")


# ----------------------------------------------------------------------------------------------------------- CLI


def _per_tracklet(value: str) -> Optional[int]:
    if value == "all":
        return None
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"--per-tracklet must be >= 1 or 'all', got {value!r}")
    return n


def add_model_args(p: argparse.ArgumentParser) -> None:
    """Model / engine arguments shared with the paraphraser."""

    p.add_argument(
        "--model-path", required=True, help="Phi-4-multimodal snapshot dir ($HF_HOME/hub/models--.../snapshots/REV)"
    )
    p.add_argument(
        "--model-id", default=None, help="'org/name@revision' recorded per line; default: derived from --model-path"
    )
    p.add_argument("--backend", choices=("vllm", "hf"), default="vllm")
    p.add_argument("--gpu-mem", type=float, default=0.4, help="vLLM gpu_memory_utilization")
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--chunk", type=int, default=1024, help="requests per generate call / per append+fsync")
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--limit", type=int, default=None, help="process only the first N jobs (smoke tests)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m cgclip.captions.captioner", description=__doc__.splitlines()[0])
    p.add_argument("--index", required=True, help="dataset index JSON (iLIDS: the --caption-index helper index)")
    p.add_argument("--out", required=True, help="captions JSONL (appended to; resumable)")
    p.add_argument("--prompt", required=True, choices=sorted(CAPTION_PROMPTS))
    p.add_argument("--per-tracklet", type=_per_tracklet, required=True, help="frames per tracklet (int) or 'all'")
    add_model_args(p)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    model_id = args.model_id if args.model_id is not None else model_id_from_path(args.model_path)
    index = DatasetIndex.load(args.index)
    jobs = select_caption_jobs(index, args.per_tracklet)
    LOG.info(
        "%s: %d train tracklets -> %d caption jobs (per_tracklet=%s)",
        args.index,
        len(index.train),
        len(jobs),
        args.per_tracklet,
    )
    generate, backend = make_image_generator(args)
    num_failed, num_selected = run_captioning(
        jobs, index.root, args.out, args.prompt, model_id, backend, generate, args.chunk, args.limit
    )
    return 1 if exceeds_failure_rate(num_failed, num_selected, "captions") else 0


if __name__ == "__main__":
    sys.exit(main())
