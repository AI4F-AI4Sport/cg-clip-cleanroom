"""Collect final_metrics.json of every run under a runs root into one markdown table (last-epoch, final eval mode).

    python scripts/summarize_runs.py --runs $CGCLIP_RUNS [--out results.md]

Rows are sorted by run name; the "paper" column quotes the paper's number when the run name maps to a table cell.
A second table groups runs that differ only in the seed suffix (`_s<seed>`) and reports mean ± sample std over seeds.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from collections import defaultdict

# Paper numbers (mAP, R1) keyed by run-name prefix (seed suffix stripped). iLIDS reports (R1, R5).
PAPER = {
    "mars_m4": (89.8, 92.5),
    "mars_tfclip_like": (89.4, 93.0),
    "mars_m1": (88.5, 91.2),
    "mars_m3": (88.5, 91.5),
    "sportsv_m4": (77.7, 90.4),
    "sportsv_tfclip_like": (77.3, 89.7),
    "sportsv_m1": (75.5, 88.6),
    "sportsv_m2": (77.3, 87.9),
    "sportsv_m3": (76.6, 89.0),
    "sportsv_mem_text": (73.1, 84.6),
    "sportsv_mem_naive": (77.2, 87.9),
    "dancev_m4": (53.5, 74.2),
    "dancev_tfclip_like": (51.7, 70.8),
}
PAPER_NOTE = {
    "sportsv": "paper SportsV is manually linked across clips; ours is not - compare deltas only",
    "dancev": "paper value = Tab S.6 MLLM-only row (M4) / TF-CLIP row (tfclip_like)",
}


def run_key(name: str) -> str:
    """'sportsv_m4_s1234' -> 'sportsv_m4'; split suffixes are kept ('ilids_m4_split3')."""

    head, sep, tail = name.rpartition("_s")
    return head if sep and tail.isdigit() else name


def main() -> None:
    p = argparse.ArgumentParser(description="Collect final_metrics.json of every run into markdown tables.")
    p.add_argument("--runs", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    lines = ["| run | feat | mode | mAP | R1 | R5 | R10 | paper (mAP / R1) |", "|---|---|---|---|---|---|---|---|"]
    by_key: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.runs, "*", "final_metrics.json"))):
        name = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            m = json.load(f)
        by_key[run_key(name)].append((name, m))
        target = PAPER.get(run_key(name))
        paper = f"{target[0]:.1f} / {target[1]:.1f}" if target else "-"
        lines.append(
            f"| {name} | {m['feat']} | {m['mode']} | {m['mAP']:.2f} | {m['R1']:.2f} | {m['R5']:.2f} | "
            f"{m['R10']:.2f} | {paper} |"
        )
    lines += ["", "| run (seeds pooled) | n | seeds | mAP mean ± std | R1 mean ± std |", "|---|---|---|---|---|"]
    for key, runs in sorted(by_key.items()):
        if len(runs) < 2:
            continue
        maps, r1s = [m["mAP"] for _, m in runs], [m["R1"] for _, m in runs]
        seeds = ",".join(name.rpartition("_s")[2] for name, _ in runs)
        lines.append(
            f"| {key} | {len(runs)} | {seeds} | {statistics.mean(maps):.2f} ± {statistics.stdev(maps):.2f} | "
            f"{statistics.mean(r1s):.2f} ± {statistics.stdev(r1s):.2f} |"
        )
    lines += ["", *[f"- {k}: {v}" for k, v in PAPER_NOTE.items()]]
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
