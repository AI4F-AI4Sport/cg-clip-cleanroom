# Preparing the data

Everything lives under two folders that the configs read from the environment:

```bash
export CGCLIP_DATA=/data/cgclip      # datasets, captions, text memories
export CGCLIP_RUNS=/data/cgclip_runs # training runs
```

## Datasets

Each script downloads one dataset and builds the frame index. The MARS and iLIDS-VID scripts check the official
counts; the two MOT scripts print theirs.

| dataset | command | needs |
|---|---|---|
| MARS | `bash scripts/data/download_mars.sh` | a Kaggle API token in `~/.kaggle/kaggle.json` |
| iLIDS-VID | `bash scripts/data/download_ilidsvid.sh mega` (or `kaggle`) | builds all 10 splits |
| DanceVReID-auto | `bash scripts/data/download_dancetrack.sh` | `hf` CLI, ~22 GB scratch |
| SportsVReID-auto | `bash scripts/data/download_sportsmot.sh` | `hf` CLI, ~27 GB scratch |

`CGCLIP_SCRATCH` (default `/tmp/cgclip_scratch`) holds the raw archives of the two MOT datasets.

SportsVReID and DanceVReID are not public, so the scripts rebuild them from SportsMOT and DanceTrack
(`scripts/build_mot_vreid.py`): each track is cropped, cut into tracklets, and the first tracklet of each identity is
the query. See [DESIGN.md](DESIGN.md#where-we-could-not-follow-the-paper) for how they differ from the paper's.

## Captions and text memories

CG-CLIP needs a text memory for each dataset: the CLIP text embedding of its captions, averaged per identity.

**MARS with the Haiku captions** (recommended): download `captions.parquet` from
[AI4Sport/mars-captions-haiku-5-5](https://huggingface.co/datasets/AI4Sport/mars-captions-haiku-5-5) and build the
memory as shown in the [README](../README.md#train-with-the-haiku-captions).

**Phi-4-multimodal captions**, the paper's captioner, for any dataset (our prompts, frame subset and paraphrases
differ from the paper's). Captioning runs in its own environment
(`requirements/caption.txt`, vLLM):

```bash
D=$CGCLIP_DATA/MARS
python -m cgclip.captions.captioner --index $D/cgclip_index.json --prompt pedestrian-v1 --per-tracklet 4 \
    --out $D/captions/pedestrian-v1_k4.jsonl --model-path $PHI4_SNAPSHOT
python -m cgclip.captions.paraphrase --captions $D/captions/pedestrian-v1_k4.jsonl \
    --out $D/captions/pedestrian-v1_k4_para2.jsonl --n 2 --model-path $PHI4_SNAPSHOT     # MARS only
python scripts/build_text_memory.py --index $D/cgclip_index.json --captions $D/captions/pedestrian-v1_k4.jsonl \
    --paraphrases $D/captions/pedestrian-v1_k4_para2.jsonl --mode caption_idtext --out $D/text_memory/caption_idtext.pt
```

The other datasets follow the same steps without paraphrases: `sports-v2` for SportsV, `dance-v2` for DanceV, and
`pedestrian-v1 --per-tracklet all` for iLIDS, run on `iLIDS-VID/cgclip_index_captions.json`. iLIDS then needs one
memory per split, built with that split's index into `iLIDS-VID/text_memory/split<N>/`.
