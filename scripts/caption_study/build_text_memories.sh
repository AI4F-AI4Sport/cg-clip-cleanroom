#!/usr/bin/env bash
# Text memories of the MARS caption study (mars-captions-haiku-5-5/STUDY.md), written to
# $CGCLIP_DATA/MARS/text_memory_haiku/:
#   haiku_all  Haiku 5.5, every train frame (509,914 captions; the released file)
#   haiku_k4   Haiku 5.5 on exactly the 33,191 frames Phi-4 captioned (4 per tracklet)
#   phi4_k4    Phi-4-multimodal on those frames, without the paraphrases the default MARS memory adds
# each as <name>_caption_idtext.pt (caption + "The person's ID is N.") and <name>_caption.pt (caption only).
# Inputs in $CGCLIP_DATA/MARS/captions/: haiku-ped-v2_all.jsonl (= the released captions.jsonl) and
# pedestrian-v1_k4.jsonl (Phi-4).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
D="${CGCLIP_DATA:?set CGCLIP_DATA to the folder that holds the datasets}/MARS"
C="$D/captions"
O="$D/text_memory_haiku"
mkdir -p "$O"

python - "$C/pedestrian-v1_k4.jsonl" "$C/haiku-ped-v2_all.jsonl" "$C/haiku-ped-v2_k4.jsonl" <<'EOF'
import json, sys
k4 = {json.loads(line)["image"] for line in open(sys.argv[1])}
with open(sys.argv[2]) as f, open(sys.argv[3], "w") as g:
    rows = [line for line in f if json.loads(line)["image"] in k4]
    g.writelines(rows)
assert len(rows) == len(k4), (len(rows), len(k4))
print(f"haiku_k4: {len(rows)} captions on the {len(k4)} Phi-4 frames")
EOF

for spec in haiku_all:haiku-ped-v2_all haiku_k4:haiku-ped-v2_k4 phi4_k4:pedestrian-v1_k4; do
  name="${spec%%:*}"
  captions="$C/${spec#*:}.jsonl"
  for mode in caption_idtext caption; do
    out="$O/${name}_$mode.pt"
    [[ -e "$out" ]] && { echo "exists: $out"; continue; }
    python scripts/build_text_memory.py --index "$D/cgclip_index.json" --captions "$captions" --mode "$mode" \
      --out "$out" --batch-size 1024
  done
done
