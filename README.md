# CG-CLIP, clean-room

[![arXiv](https://img.shields.io/badge/arXiv-2604.07740-b31b1b.svg)](https://arxiv.org/abs/2604.07740)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20weights-AI4Sport%2Fcg--clip--cleanroom-yellow)](https://huggingface.co/AI4Sport/cg-clip-cleanroom)
[![Captions](https://img.shields.io/badge/%F0%9F%A4%97%20captions-mars--captions--haiku--5--5-yellow)](https://huggingface.co/datasets/AI4Sport/mars-captions-haiku-5-5)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An unofficial PyTorch implementation of **CG-CLIP**, the caption-guided CLIP model for video person re-identification
from [*Beyond Pedestrians: Caption-Guided CLIP Framework for High-Difficulty Video-based Person
Re-Identification*](https://arxiv.org/abs/2604.07740). We are not affiliated with the authors. No official code was
public when we wrote it (checked December 2026), so we worked from the paper alone. It comes with trained weights.

CG-CLIP adds two parts to a CLIP image encoder:
- **Caption-guided memory refinement (CMR)** uses captions of each person to refine the per-identity memory the model
  is trained against.
- **Token-based feature extraction (TFE)** pools each frame's tokens with learned queries.

Inference needs images only.

## Results

| dataset | metric | ours | paper |
|---|---|---|---|
| MARS | mAP / R1 | 88.60 / 92.17 | 89.8 / 92.5 |
| MARS, with [Haiku 5.5 captions](https://github.com/AI4F-AI4Sport/mars-captions-haiku-5-5) | mAP / R1 | 88.78 / 92.27 | |
| iLIDS-VID (10 splits) | R1 / R5 | 92.27 / 99.07 | 96.7 / 99.9 |
| DanceVReID (rebuilt from DanceTrack) | mAP / R1 | 54.76 / 74.81 | 53.5 / 74.2 |

All rows are seed 1234.
- **iLIDS-VID:** the paper does not state its protocol. Ours is the mean over the 10 standard splits.
- **DanceVReID:** the paper column is its "MLLM only" row (Tab S.6), the setting closest to ours. Its main result,
  with manual annotations, is 53.8 / 76.0. Over 3 seeds we get 54.01 ± 0.65 mAP.
- **Haiku captions:** over 3 seeds, 88.73 ± 0.18 mAP against 88.55 ± 0.05 with Phi-4, within seed noise.

A gap in this table is a gap in our reimplementation, not evidence that the paper's numbers are wrong.
[docs/RESULTS.md](docs/RESULTS.md) has the ablations, the seeds, and the results we could not reproduce.

## Install

```bash
pip install git+https://github.com/AI4F-AI4Sport/cg-clip-cleanroom
```

Python 3.10+ and PyTorch 2.1+. Install the PyTorch build for your CUDA first if you train.

## Use a trained model

```python
import torch
from PIL import Image
from cgclip.data.sampling import dense_clips
from cgclip.export.inference import CGCLIPInference

model = CGCLIPInference.from_pretrained(
    "AI4Sport/cg-clip-cleanroom", subfolder="mars-haiku", device="cuda", sie_mode="skip"
)

frames = [Image.open(p).convert("RGB") for p in tracklet]  # one person's frames, in order
x = model.preprocess(frames)                               # (N, 3, 256, 128)
clips = torch.stack([x[i] for i in dense_clips(len(frames), 8)])
feature = model(clips).mean(0)                             # (1280,)
```

Compare features with cosine similarity. `sie_mode="skip"` ignores the camera; the MARS scores were measured with the
camera embedding (`sie_mode="camid:k"`, see the model card). The three models (`mars-haiku`, `mars-phi4`, `dancev`) are
listed on the [model card](https://huggingface.co/AI4Sport/cg-clip-cleanroom).

## Train

1. Download and index the datasets, then build the caption memories: see [docs/DATA.md](docs/DATA.md).
2. Train. Each run writes its metrics and an exported model to `$CGCLIP_RUNS/<name>/`:

```bash
python scripts/train.py --config configs/mars.yaml --name mars_m4_s1234
python scripts/train.py --config configs/mars.yaml --config configs/ablations/m1_baseline.yaml --name mars_m1_s1234
```

The paper's ablations (Tab 3-6, S.3-S.5) have configs in [`configs/ablations/`](configs/ablations). We ran only
some of them.
[docs/DESIGN.md](docs/DESIGN.md) lists the choices we made where the paper is silent.

### Train with the Haiku captions

The [MARS captions by Claude Haiku 5.5](https://huggingface.co/datasets/AI4Sport/mars-captions-haiku-5-5) describe
every MARS train frame. To train with them:

```bash
pip install pyarrow   # to read the parquet file
python -c "import json, pyarrow.parquet as pq; [print(json.dumps({**r, 'ok': True})) for r in pq.read_table('captions.parquet').to_pylist()]" > captions.jsonl
python scripts/build_text_memory.py --index $CGCLIP_DATA/MARS/cgclip_index.json --captions captions.jsonl \
    --mode caption_idtext --out $CGCLIP_DATA/MARS/text_memory_haiku/haiku_all_caption_idtext.pt
python scripts/train.py --config configs/mars.yaml --name mars_m4_haiku_s1234 \
    --set memory.text_memory=haiku_all_caption_idtext 'memory.text_memory_dir=$CGCLIP_DATA/MARS/text_memory_haiku'
```

## Develop

```bash
pip install -e ".[test]"
pytest              # ~760 CPU tests with tiny random weights, under a minute
pytest -m gpu       # checks against the real OpenAI CLIP weights
```

| path | contents |
|---|---|
| `cgclip/model/` | backbone, CMR (`cmr.py`), TFE (`tfe.py`), memories |
| `cgclip/captions/` | Phi-4-multimodal captioning and text memories |
| `cgclip/data/`, `cgclip/eval/` | datasets, sampling, CMC and mAP |
| `cgclip/export/` | exported inference models |
| `scripts/` | training, evaluation, data preparation; `caption_study/` made the Haiku captions |

## Citation

CG-CLIP is the work of its authors. If you use this implementation, please cite their paper:

```bibtex
@article{hamano2026beyond,
  title   = {Beyond Pedestrians: Caption-Guided CLIP Framework for High-Difficulty Video-based Person
             Re-Identification},
  author  = {Hamano, Shogo and Wakasugi, Shunya and Sato, Tatsuhito and Nakamura, Sayaka},
  journal = {arXiv preprint arXiv:2604.07740},
  year    = {2026}
}
```

## License

The code is MIT. `cgclip/clip/` is adapted from [OpenAI CLIP](https://github.com/openai/CLIP) and keeps its MIT
notice. The MARS weights and the Haiku captions are CC BY 4.0. The DanceV weights are CC BY-NC 4.0,
because DanceTrack is for non-commercial research only. The datasets themselves are not redistributed.
