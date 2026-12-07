#!/usr/bin/env bash
# iLIDS-VID. The source is an explicit argument (no automatic fallback):
#   download_ilidsvid.sh mega     the official MEGA tar, via mega.py in a throwaway venv
#   download_ilidsvid.sh kaggle   the Kaggle mirror aveocr/ilids-vid (needs ~/.kaggle/kaggle.json)
# Either way $CGCLIP_DATA/iLIDS-VID must end up with i-LIDS-VID/sequences/cam{1,2}/ and
# "train-test people splits/train_test_splits_ilidsvid.mat"; then all 10 split indexes and the caption index are built.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
data="${CGCLIP_DATA:?set CGCLIP_DATA to the folder that holds the datasets}"
scratch="${CGCLIP_SCRATCH:-/tmp/cgclip_scratch}"
die() { echo "$(basename "$0"): $*" >&2; exit 1; }
mega_url='https://mega.nz/#!ZzZgwKpQ!nQuTo9h9gRGBQ4l6k1VZDHYXDckfyg0-SKGOhrk5CSk'
root="$data/iLIDS-VID"
raw="$scratch/raw/iLIDS-VID"

[[ $# -eq 1 ]] || die "usage: $(basename "$0") mega|kaggle"
mkdir -p "$root" "$raw"
case "$1" in
  mega)
    mega_venv="$scratch/mega-venv"
    python3 -m virtualenv "$mega_venv"
    "$mega_venv/bin/pip" install mega.py
    "$mega_venv/bin/python" -c 'import sys; from mega import Mega; Mega().login().download_url(sys.argv[1], sys.argv[2])' \
      "$mega_url" "$raw"
    tars=("$raw"/*.tar)
    [[ ${#tars[@]} -eq 1 && -f "${tars[0]}" ]] || die "expected exactly one .tar in $raw after the MEGA download"
    tar xf "${tars[0]}" -C "$root"
    ;;
  kaggle)
    [[ -f "$HOME/.kaggle/kaggle.json" ]] || die "missing ~/.kaggle/kaggle.json (Kaggle API token)"
    kaggle datasets download -d aveocr/ilids-vid -p "$root" --unzip
    ;;
  *)
    die "unknown source '$1' (expected mega or kaggle)"
    ;;
esac

[[ -d "$root/i-LIDS-VID/sequences/cam1" && -d "$root/i-LIDS-VID/sequences/cam2" ]] \
  || die "missing $root/i-LIDS-VID/sequences/cam{1,2}"
[[ -f "$root/train-test people splits/train_test_splits_ilidsvid.mat" ]] \
  || die "missing '$root/train-test people splits/train_test_splits_ilidsvid.mat' (official split file; no random splits)"

cd "$repo"
python scripts/build_index.py --dataset ilidsvid --root "$root" --out "$root" --all-splits
python scripts/build_index.py --dataset ilidsvid --root "$root" --out "$root" --caption-index
