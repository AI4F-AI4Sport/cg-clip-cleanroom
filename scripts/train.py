"""Train one CG-CLIP run.

python scripts/train.py --config A.yaml [--config B.yaml ...] --name RUN [--set k=v [k=v ...] ...] [--resume PATH]
                        [--device cuda|cpu]

`--name` sets run.name and `--device` run.device. Any exception propagates (non-zero exit).
"""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from cgclip.config import load_config
from cgclip.engine.trainer import Trainer


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CG-CLIP")
    parser.add_argument(
        "--config", action="append", required=True, help="YAML config; repeat to overlay fragments in order"
    )
    parser.add_argument("--name", required=True, help="run name (run.name); the run dir is run.output_root/NAME")
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="+",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="config overrides a.b.c=VALUE (VALUE parsed as YAML); repeatable",
    )
    parser.add_argument("--resume", default=None, help="resumable training checkpoint (last.pt) to continue from")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None, help="overrides run.device")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> dict:
    args = parse_args(argv)
    overrides = list(args.overrides) + [f"run.name={json.dumps(args.name)}"]
    if args.device is not None:
        overrides.append(f"run.device={args.device}")
    cfg = load_config(args.config, overrides)
    return Trainer(cfg, resume=args.resume).fit()


if __name__ == "__main__":
    main()
