#!/usr/bin/env bash
# SportsMOT train/val from Hugging Face, extracted in $CGCLIP_SCRATCH, then the SportsVReID-auto crops + index in
# $CGCLIP_DATA. Needs ~27 GB of scratch and ~6-9 GB for the crops.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
data="${CGCLIP_DATA:?set CGCLIP_DATA to the folder that holds the datasets}"
scratch="${CGCLIP_SCRATCH:-/tmp/cgclip_scratch}"
die() { echo "$(basename "$0"): $*" >&2; exit 1; }
raw="$scratch/raw/SportsMOT"
out="$data/SportsVReID-auto"

mkdir -p "$raw"
hf download MCG-NJU/SportsMOT --repo-type dataset \
  --include "dataset/train.tar" --include "dataset/val.tar" --include "splits_txt/*" --local-dir "$raw"
for split in train val; do
  marker="$raw/dataset/.extracted_$split"
  if [[ ! -f "$marker" ]]; then
    # The tars were packed on macOS: every entry has an AppleDouble `._` twin (e.g. img1/._000152.jpg) that GNU
    # tar writes out as a file and the strict frame-name check in list_frame_images rejects.
    tar xf "$raw/dataset/$split.tar" -C "$raw/dataset" --exclude='._*'
    touch "$marker"
  fi
  [[ -d "$raw/dataset/$split" ]] || die "expected $raw/dataset/$split after extracting $split.tar"
done

cd "$repo"
python scripts/build_mot_vreid.py --source sportsmot --raw "$raw/dataset" --out "$out" \
  --min-height 48 --max-gap 10 --chunk-len 50 --workers 6
