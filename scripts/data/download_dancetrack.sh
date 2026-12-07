#!/usr/bin/env bash
# DanceTrack train1/train2/val from Hugging Face, unzipped in $CGCLIP_SCRATCH, then the DanceVReID-auto crops + index
# in $CGCLIP_DATA. Needs ~22 GB of scratch and ~6-9 GB for the crops.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
data="${CGCLIP_DATA:?set CGCLIP_DATA to the folder that holds the datasets}"
scratch="${CGCLIP_SCRATCH:-/tmp/cgclip_scratch}"
die() { echo "$(basename "$0"): $*" >&2; exit 1; }
raw="$scratch/raw/DanceTrack"
out="$data/DanceVReID-auto"

mkdir -p "$raw"
hf download noahcao/dancetrack --repo-type dataset \
  --include train1.zip --include train2.zip --include val.zip --local-dir "$raw"
for part in train1 train2 val; do
  marker="$raw/.extracted_$part"
  if [[ ! -f "$marker" ]]; then
    unzip -q -o "$raw/$part.zip" -d "$raw" -x '*.DS_Store'
    touch "$marker"
  fi
  [[ -d "$raw/$part" ]] || die "expected $raw/$part after unzipping $part.zip"
done

cd "$repo"
python scripts/build_mot_vreid.py --source dancetrack --raw "$raw" --out "$out" \
  --min-height 0 --max-gap 10 --chunk-len 50 --workers 6
