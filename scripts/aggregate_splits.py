"""Average evaluation metrics over iLIDS-VID splits.

python scripts/aggregate_splits.py --inputs split0.json split1.json ... --out mean.json

Each input is an evaluation JSON (`scripts/evaluate.py` output or a run's `final_metrics.json`) with top-level
mAP / R1 / R5 / R10 / R20, `mode`, `feat` and `split_id` (and optionally `per_feat`). All inputs must share mode and
feat and have distinct split ids. Reports mean and sample std (ddof=1) per metric.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

METRIC_KEYS = ("mAP", "R1", "R5", "R10", "R20")


def mean_std(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "values": [float(v) for v in arr]}


def aggregate(results: list[dict], paths: list[str]) -> dict:
    if len(results) < 2:
        raise ValueError(f"need at least 2 split results to aggregate, got {len(results)}")
    for key in ("mode", "feat", "split_id") + METRIC_KEYS:
        missing = [p for p, r in zip(paths, results) if key not in r]
        if missing:
            raise ValueError(f"key {key!r} missing in {missing}")
    for key in ("mode", "feat"):
        values = sorted({r[key] for r in results})
        if len(values) != 1:
            raise ValueError(f"inputs disagree on {key!r}: {values}")
    split_ids = [r["split_id"] for r in results]
    if len(set(split_ids)) != len(split_ids):
        raise ValueError(f"duplicate split ids in inputs: {split_ids}")
    out = {
        "num_splits": len(results),
        "inputs": [os.path.abspath(p) for p in paths],
        "mode": results[0]["mode"],
        "feat": results[0]["feat"],
        "std_ddof": 1,
        "split_ids": split_ids,
    }
    for key in METRIC_KEYS:
        out[key] = mean_std([r[key] for r in results])
    has_per_feat = ["per_feat" in r for r in results]
    if any(has_per_feat):
        if not all(has_per_feat):
            raise ValueError("either every input or none must carry per_feat")
        variants = [sorted(r["per_feat"]) for r in results]
        if any(v != variants[0] for v in variants):
            raise ValueError(f"inputs disagree on per_feat variants: {variants}")
        out["per_feat"] = {
            name: {key: mean_std([r["per_feat"][name][key] for r in results]) for key in METRIC_KEYS}
            for name in variants[0]
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, nargs="+", help="per-split metrics JSON files")
    ap.add_argument("--out", required=True, help="output JSON with mean / std per metric")
    args = ap.parse_args()
    results = []
    for path in args.inputs:
        with open(path, "r", encoding="utf-8") as f:
            results.append(json.load(f))
    out = aggregate(results, args.inputs)
    parent = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(parent, exist_ok=True)
    tmp = f"{args.out}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, args.out)
    summary = {k: f"{out[k]['mean']:.2f} ± {out[k]['std']:.2f}" for k in METRIC_KEYS}
    print(
        "CGCLIP_AGGREGATE_DONE " + json.dumps({"num_splits": out["num_splits"], **summary}, ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
