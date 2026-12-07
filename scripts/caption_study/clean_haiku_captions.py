"""Raw Haiku runner output -> the released captions (mars-captions-haiku-5-5/STUDY.md §1). Stdlib only.

1. One row per image: the runner appends a row per attempt, so an image retried after a failure or a refusal has
   several rows; the LAST row wins, rows keep the order in which their image first appeared.
2. The model refused the 40 tracklets in REFUSED at least once, taking the adults in them for children, and carried
   that misreading into their captions: "girl" in 21.6% of their frames vs 1.1% elsewhere. In those tracklets only,
   the word "girl" becomes "woman".

    python scripts/caption_study/clean_haiku_captions.py RAW.jsonl OUT.jsonl
"""

from __future__ import annotations

import json
import re
import sys

GIRL = re.compile(r"\bgirl\b")
# compiled from the refusals in the runner log (the runner retries any empty reply)
REFUSED = frozenset(
    """
0001C1T0020 0001C2T0035 0001C2T0047 0001C2T0051 0001C5T0086 0001C5T0087 0001C5T0088 0001C5T0089
0001C5T0096 0001C5T0124 0001C5T0127 0001C5T0128 0001C5T0134 0001C5T0157 0001C5T0163 0001C5T0165
0001C5T0176 0107C3T0010 0109C4T0012 0197C3T0016 0207C6T0044 0207C6T0051 0227C1T0001 0283C2T0005
0283C3T0008 0283C3T0009 0283C6T0011 0299C6T0037 0309C1T0006 0335C3T0003 0665C1T0002 0689C3T0015
0811C3T0013 1017C1T0001 1017C5T0020 1069C1T0001 1115C1T0004 1173C5T0012 1253C1T0002 1335C2T0013
    """.split()
)


def main(raw_path: str, out_path: str) -> None:
    rows: dict[str, dict] = {}
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["image"]] = r  # dicts keep first-insertion order; the value is the last row
    changed = 0
    for r in rows.values():
        if not r["ok"]:
            raise ValueError(f"{r['image']}: last row is not ok ({r.get('error')})")
        if r["tracklet"] in REFUSED:
            caption = GIRL.sub("woman", r["caption"])
            changed += caption != r["caption"]
            r["caption"] = caption
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} images, {changed} captions changed in {len(REFUSED)} refused tracklets -> {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
