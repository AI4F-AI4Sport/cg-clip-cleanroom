"""Build a dataset index JSON.

build_index.py --dataset {mars,ilidsvid,synthetic} --root R --out FILE [--split-id N]
build_index.py --dataset ilidsvid --root R --out DIR --all-splits     -> DIR/cgclip_index_split{0..9}.json
build_index.py --dataset ilidsvid --root R --out DIR --caption-index  -> DIR/cgclip_index_captions.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Optional, Sequence

# Importing any cgclip.data module runs cgclip/data/__init__.py, which registers the builders.
from cgclip.data.ilidsvid import build_ilidsvid_caption_index, num_ilidsvid_splits
from cgclip.registry import DATASET_BUILDERS
from cgclip.types import DatasetIndex


def _save(index: DatasetIndex, path: str) -> None:
    index.save(path)
    print(f"wrote {path}: {json.dumps(index.meta['counts'])}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["mars", "ilidsvid", "synthetic"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True, help="index JSON path; a directory with --all-splits/--caption-index")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split-id", type=int, default=0)
    mode.add_argument("--all-splits", action="store_true", help="iLIDS-VID only: every split of ls_set")
    mode.add_argument("--caption-index", action="store_true", help="iLIDS-VID only: caption helper index")
    args = parser.parse_args(argv)

    if (args.all_splits or args.caption_index) and args.dataset != "ilidsvid":
        parser.error("--all-splits / --caption-index are only defined for --dataset ilidsvid")
    builder = DATASET_BUILDERS.get(args.dataset)
    if args.all_splits:
        os.makedirs(args.out, exist_ok=True)
        for split_id in range(num_ilidsvid_splits(args.root)):
            _save(builder(args.root, split_id), os.path.join(args.out, f"cgclip_index_split{split_id}.json"))
    elif args.caption_index:
        os.makedirs(args.out, exist_ok=True)
        _save(build_ilidsvid_caption_index(args.root), os.path.join(args.out, "cgclip_index_captions.json"))
    else:
        _save(builder(args.root, args.split_id), args.out)


if __name__ == "__main__":
    main()
