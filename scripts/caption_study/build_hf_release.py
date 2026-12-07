"""Build the Hugging Face dataset folder of the MARS Haiku 5.5 captions (AI4Sport/mars-captions-haiku-5-5).

    python scripts/caption_study/build_hf_release.py CAPTIONS.jsonl README.md OUT_DIR

CAPTIONS.jsonl is the cleaned runner output (clean_haiku_captions.py); README.md is the README of the
mars-captions-haiku-5-5 GitHub repository. OUT_DIR receives
  captions.parquet          one row per MARS bbox_train image (schema below), sorted by image path
  README.md                 the dataset card: the Hugging Face metadata header below + the GitHub README
Every check that fails raises: counts must equal the official MARS train split (625 ids, 8,298 tracklets,
509,914 images) and every image name must parse as <pid>C<camera>T<tracklet>F<frame>.jpg.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

NAME = re.compile(r"^bbox_train/(\d{4})/(\1)C(\d)T(\d{4})F(\d{3})\.jpg$")
MARS_TRAIN = {"identities": 625, "tracklets": 8298, "images": 509914}
CARD_HEADER = """---
license: cc-by-4.0
language:
- en
pretty_name: MARS captions by Claude Haiku 5.5
size_categories:
- 100K<n<1M
task_categories:
- image-to-text
- text-to-image
tags:
- person-re-identification
- video-person-reid
- mars
- captions
- synthetic-captions
configs:
- config_name: default
  data_files:
  - split: train
    path: captions.parquet
---

"""
SCHEMA = pa.schema(
    [
        ("image", pa.string()),  # path relative to the MARS root, e.g. bbox_train/0001/0001C1T0001F001.jpg
        ("pid", pa.string()),  # identity, 4 digits
        ("camera", pa.int8()),  # 1..6
        ("tracklet", pa.string()),  # <pid>C<camera>T<tracklet>, e.g. 0001C1T0001
        ("frame", pa.int16()),  # frame number inside the tracklet (the F field)
        ("caption", pa.string()),
    ]
)


def main(captions_path: str, readme_path: str, out_dir: str) -> None:
    rows = []
    with open(captions_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            m = NAME.match(r["image"])
            if m is None:
                raise ValueError(f"unexpected image name {r['image']!r}")
            if not r["ok"] or not r["caption"].strip():
                raise ValueError(f"{r['image']}: no caption")
            if r["model"] != "claude-haiku-5-5" or r["prompt_id"] != "haiku-ped-v2":
                raise ValueError(f"{r['image']}: model {r['model']!r} prompt {r['prompt_id']!r}")
            pid, _, cam, trk, frame = m.groups()
            rows.append(
                {
                    "image": r["image"],
                    "pid": pid,
                    "camera": int(cam),
                    "tracklet": f"{pid}C{cam}T{trk}",
                    "frame": int(frame),
                    "caption": r["caption"],
                }
            )
    rows.sort(key=lambda r: r["image"])
    counts = {
        "identities": len({r["pid"] for r in rows}),
        "tracklets": len({r["tracklet"] for r in rows}),
        "images": len({r["image"] for r in rows}),
    }
    if counts != MARS_TRAIN or len(rows) != MARS_TRAIN["images"]:
        raise ValueError(f"counts {counts} (rows {len(rows)}) != MARS train {MARS_TRAIN}")

    os.makedirs(out_dir, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    pq.write_table(table, os.path.join(out_dir, "captions.parquet"), compression="zstd", row_group_size=65536)
    with open(readme_path, encoding="utf-8") as f, open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as g:
        g.write(CARD_HEADER + f.read())
    back = pq.read_table(os.path.join(out_dir, "captions.parquet")).to_pylist()
    if back != rows:
        raise ValueError("parquet round trip differs")
    digest = hashlib.sha256(open(os.path.join(out_dir, "captions.parquet"), "rb").read()).hexdigest()
    print(
        json.dumps(
            {
                **counts,
                "distinct_captions": len({r["caption"] for r in rows}),
                "parquet_bytes": os.path.getsize(os.path.join(out_dir, "captions.parquet")),
                "parquet_sha256": digest,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
