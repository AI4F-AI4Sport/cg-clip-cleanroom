"""Caption sanity report. CLI: `python -m cgclip.captions.stats CAPTIONS.jsonl` (training venv: needs the
CLIP tokenizer). Prints the report to stdout; exits 1 when the stop rule fires (ok-rate < 99% or more than 20%
of identities share their most frequent caption with another identity)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from typing import Callable, Optional, Sequence

import numpy as np

from cgclip.clip.tokenizer import get_tokenizer

MAX_CONTENT_TOKENS = 75  # 77-token context minus SOT and EOT
MIN_OK_RATE = 0.99
MAX_SHARED_TOP_FRACTION = 0.20


def caption_stats(records: Sequence[dict], encode: Callable[[str], list[int]]) -> dict:
    """Statistics over captions JSONL records. Identities are grouped by the record `pid`. An identity's most
    frequent caption breaks ties by string order. ValueError if there are no ok captions."""

    ok = [r for r in records if r["ok"]]
    if not ok:
        raise ValueError(f"no ok captions among {len(records)} records")
    captions = [r["caption"] for r in ok]
    words = np.array([len(c.split()) for c in captions], dtype=np.float64)
    tokens = np.array([len(encode(c)) for c in captions], dtype=np.float64)
    by_pid: dict[str, Counter] = {}
    for r in ok:
        by_pid.setdefault(r["pid"], Counter())[r["caption"]] += 1
    top = {pid: min(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0] for pid, cnt in by_pid.items()}
    top_owners = Counter(top.values())
    shared = sum(1 for caption in top.values() if top_owners[caption] > 1)
    return {
        "count": len(records),
        "ok": len(ok),
        "ok_rate": len(ok) / len(records),
        "words_mean": float(words.mean()),
        "words_p95": float(np.percentile(words, 95)),
        "tokens_p95": float(np.percentile(tokens, 95)),
        "tokens_over_75": int((tokens > MAX_CONTENT_TOKENS).sum()),
        "distinct_ratio": len(set(captions)) / len(captions),
        "identities": len(top),
        "shared_top_fraction": shared / len(top),
    }


def stop_reasons(stats: dict) -> list[str]:
    """The stop rule violations (empty list = proceed to building text memories)."""

    reasons = []
    if stats["ok_rate"] < MIN_OK_RATE:
        reasons.append(f"ok_rate {stats['ok_rate']:.4f} < {MIN_OK_RATE}")
    if stats["shared_top_fraction"] > MAX_SHARED_TOP_FRACTION:
        reasons.append(f"shared_top_fraction {stats['shared_top_fraction']:.4f} > {MAX_SHARED_TOP_FRACTION}")
    return reasons


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m cgclip.captions.stats", description=__doc__.splitlines()[0])
    p.add_argument("captions", help="captions JSONL")
    args = p.parse_args(argv)
    with open(args.captions, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    stats = caption_stats(records, get_tokenizer().encode)
    print(f"file: {args.captions}")
    for key, value in stats.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    reasons = stop_reasons(stats)
    print("verdict: " + ("STOP and inspect: " + "; ".join(reasons) if reasons else "ok"))
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
