"""Caption-to-caption paraphrasing with Phi-4 (MARS only by default). CLI:
`python -m cgclip.captions.paraphrase`. Caption venv; text-only requests, no LoRA. Output: paraphrase JSONL,
one line per (image, k), k in [0, n)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Callable, Optional, Sequence

from cgclip.captions.captioner import (
    HF_BATCH,
    add_model_args,
    append_jsonl,
    exceeds_failure_rate,
    hf_generate,
    load_hf,
    load_vllm,
    model_id_from_path,
    read_jsonl,
)
from cgclip.captions.postprocess import clean_paraphrase
from cgclip.captions.prompts import paraphrase_request

LOG = logging.getLogger("cgclip.captions.paraphrase")

_RECORD_KEYS = {"image", "pid", "label", "k", "source_caption", "paraphrase", "ok"}

TextGenerator = Callable[[list[str]], list[list[str]]]  # source captions -> n raw outputs per caption


def ok_captions(captions_path: str) -> list[dict]:
    """The ok=true records of a captions JSONL, in file order. ValueError on a duplicate image or a missing file."""

    records = read_jsonl(captions_path)
    if not records:
        raise ValueError(f"{captions_path}: no caption records (missing or empty file)")
    seen: set[str] = set()
    for i, rec in enumerate(records):
        if rec["image"] in seen:
            raise ValueError(f"{captions_path} record {i + 1}: duplicate image {rec['image']!r}")
        seen.add(rec["image"])
    return [r for r in records if r["ok"]]


def _check_existing(records: list[dict], out_path: str, sources: dict[str, dict], n: int) -> dict[str, list[dict]]:
    done: dict[str, list[dict]] = {}
    for i, rec in enumerate(records):
        where = f"{out_path} record {i + 1}"
        missing = _RECORD_KEYS - set(rec)
        if missing:
            raise ValueError(f"{where}: missing keys {sorted(missing)}")
        src = sources.get(rec["image"])
        if src is None:
            raise ValueError(f"{where}: image {rec['image']!r} has no ok caption in the captions file")
        if rec["source_caption"] != src["caption"]:
            raise ValueError(f"{where}: source_caption differs from the current caption of {rec['image']!r}")
        done.setdefault(rec["image"], []).append(rec)
    for image, recs in done.items():
        ks = sorted(r["k"] for r in recs)
        if ks != list(range(n)):
            raise ValueError(f"{out_path}: image {image!r} has paraphrase k={ks}, expected {list(range(n))} (--n {n})")
    return done


def run_paraphrasing(
    captions_path: str, out_path: str, n: int, generate: TextGenerator, chunk: int, limit: Optional[int] = None
) -> tuple[int, int]:
    """Paraphrase the first `limit` (all if None) ok captions of `captions_path` n times each into `out_path`,
    resuming (images already paraphrased are skipped; they must carry exactly k = 0..n-1 and the same source
    caption). Appends and fsyncs once per chunk. Returns (failed paraphrase records, total paraphrase records) over
    the selected captions."""

    if n < 1 or chunk < 1:
        raise ValueError(f"n and chunk must be >= 1, got n={n}, chunk={chunk}")
    sources = ok_captions(captions_path)
    selected = sources if limit is None else sources[:limit]
    done = _check_existing(read_jsonl(out_path), out_path, {s["image"]: s for s in sources}, n)
    pending = [s for s in selected if s["image"] not in done]
    LOG.info(
        "%d selected captions, %d already paraphrased, %d pending (n=%d) -> %s",
        len(selected),
        len(selected) - len(pending),
        len(pending),
        n,
        out_path,
    )
    start = time.monotonic()
    for c0 in range(0, len(pending), chunk):
        batch = pending[c0 : c0 + chunk]
        outputs = generate([s["caption"] for s in batch])
        if len(outputs) != len(batch) or any(len(o) != n for o in outputs):
            raise RuntimeError(
                f"generator returned {[len(o) for o in outputs]} outputs for {len(batch)} captions, expected {n} each"
            )
        records = []
        for src, raws in zip(batch, outputs):
            recs = []
            for k, raw in enumerate(raws):
                text, error = clean_paraphrase(raw)
                rec = {
                    "image": src["image"],
                    "pid": src["pid"],
                    "label": src["label"],
                    "k": k,
                    "source_caption": src["caption"],
                    "paraphrase": text,
                    "ok": error is None,
                }
                if error is not None:
                    rec["error"] = error
                recs.append(rec)
            records += recs
            done[src["image"]] = recs
        append_jsonl(out_path, records)
        n_done = c0 + len(batch)
        LOG.info(
            "paraphrased %d / %d pending captions (%.2f captions/s)",
            n_done,
            len(pending),
            n_done / max(time.monotonic() - start, 1e-9),
        )
    recs = [r for s in selected for r in done[s["image"]]]
    return sum(1 for r in recs if not r["ok"]), len(recs)


def make_text_generator(args: argparse.Namespace) -> tuple[TextGenerator, str]:
    """-> (generate(captions) -> n raw outputs each, backend string) for --backend vllm | hf. Sampling:
    temperature / top-p from the CLI, n samples per caption."""

    if args.backend == "vllm":
        from vllm import SamplingParams

        llm, backend = load_vllm(args.model_path, args.max_num_seqs, args.gpu_mem, vision=False)
        params = SamplingParams(
            n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_new_tokens, stop=["<|end|>"]
        )

        def generate_vllm(captions: list[str]) -> list[list[str]]:
            outputs = llm.generate([paraphrase_request(c) for c in captions], sampling_params=params)
            return [[c.text for c in o.outputs] for o in outputs]

        return generate_vllm, backend
    if args.backend == "hf":
        model, processor, generation_config, backend = load_hf(args.model_path)

        def generate_hf(captions: list[str]) -> list[list[str]]:
            out: list[list[str]] = []
            for b0 in range(0, len(captions), HF_BATCH):
                batch = captions[b0 : b0 + HF_BATCH]
                flat = hf_generate(
                    model,
                    processor,
                    generation_config,
                    [paraphrase_request(c) for c in batch],
                    None,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_return_sequences=args.n,
                )
                out += [flat[i * args.n : (i + 1) * args.n] for i in range(len(batch))]
            return out

        return generate_hf, backend
    raise ValueError(f"unknown backend {args.backend!r}; expected vllm | hf")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m cgclip.captions.paraphrase", description=__doc__.splitlines()[0])
    p.add_argument("--captions", required=True, help="captions JSONL from the captioner")
    p.add_argument("--out", required=True, help="paraphrases JSONL (appended to; resumable)")
    p.add_argument("--n", type=int, default=2, help="paraphrases per caption")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    add_model_args(p)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    model_id = args.model_id if args.model_id is not None else model_id_from_path(args.model_path)
    generate, backend = make_text_generator(args)
    LOG.info("paraphrasing with %s (%s)", model_id, backend)
    num_failed, num_total = run_paraphrasing(args.captions, args.out, args.n, generate, args.chunk, args.limit)
    return 1 if exceeds_failure_rate(num_failed, num_total, "paraphrases") else 0


if __name__ == "__main__":
    sys.exit(main())
