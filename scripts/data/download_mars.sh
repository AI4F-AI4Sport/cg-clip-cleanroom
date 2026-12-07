#!/usr/bin/env bash
# MARS: info/ from the official evaluation repo, images from the Kaggle mirror (needs a Kaggle API token in
# ~/.kaggle/kaggle.json), bbox_{train,test} normalised into $CGCLIP_DATA/MARS via symlinks, then the index
# (build_index.py asserts the official counts).
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
data="${CGCLIP_DATA:?set CGCLIP_DATA to the folder that holds the datasets}"
scratch="${CGCLIP_SCRATCH:-/tmp/cgclip_scratch}"
die() { echo "$(basename "$0"): $*" >&2; exit 1; }
info_url=https://raw.githubusercontent.com/liangzheng06/MARS-evaluation/master/info
raw="$data/raw/MARS"
root="$data/MARS"

[[ -f "$HOME/.kaggle/kaggle.json" ]] || die "missing ~/.kaggle/kaggle.json (Kaggle API token)"

mkdir -p "$root/info" "$raw"
for f in tracks_train_info.mat tracks_test_info.mat query_IDX.mat train_name.txt test_name.txt; do
  curl -fsSL --retry 3 -o "$root/info/$f" "$info_url/$f"
done

if [[ ! -d "$raw/bbox_test" ]]; then
  kaggle datasets download -d tusharbadlani0/mars-reid-data -p "$raw" --unzip
fi

# The mirror nests bbox_X/bbox_X/<pid>/; the builder expects $root/bbox_X/<pid>/.
for split in bbox_train bbox_test; do
  if [[ -d "$raw/$split/$split" ]]; then
    src="$raw/$split/$split"
  elif [[ -d "$raw/$split" ]]; then
    src="$raw/$split"
  else
    die "neither $raw/$split/$split nor $raw/$split exists after the Kaggle download"
  fi
  ln -sfn "$src" "$root/$split"
done

cd "$repo"
python scripts/build_index.py --dataset mars --root "$root" --out "$root/cgclip_index.json"
