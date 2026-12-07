"""SportsMOT / DanceTrack -> SportsVReID-auto / DanceVReID-auto crops + index."""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from cgclip.data.mot_vreid import SOURCES, build_mot_vreid


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=sorted(SOURCES))
    parser.add_argument("--raw", required=True, help="folder holding train/ val/ (sportsmot) or train1/ train2/ val/")
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-height", type=float, required=True, help="sportsmot 48, dancetrack 0")
    parser.add_argument("--max-gap", type=int, default=10)
    parser.add_argument("--chunk-len", type=int, default=50)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--max-seqs", type=int, default=None, help="first N sequences per split (smoke builds)")
    args = parser.parse_args(argv)
    index = build_mot_vreid(
        args.source,
        args.raw,
        args.out,
        min_height=args.min_height,
        max_gap=args.max_gap,
        chunk_len=args.chunk_len,
        workers=args.workers,
        jpeg_quality=args.jpeg_quality,
        max_seqs=args.max_seqs,
    )
    print(f"{index.dataset}: {json.dumps(index.meta['counts'])}", flush=True)


if __name__ == "__main__":
    main()
