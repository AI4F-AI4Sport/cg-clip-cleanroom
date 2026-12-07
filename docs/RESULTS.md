# Results

Setup for every number:
- seed 1234 unless a seed is given; one A100;
- the last epoch, no model selection on the test set;
- dense test sampling (every frame);
- MLLM-only captions with the ID sentence.

The test feature is `cat[b, b̂]` (1280-d), or `b` (512-d) for models without TFE.
Over 3 seeds the standard deviation is 0.05-0.2 mAP on MARS and 0.2-0.65 on DanceV-auto and SportsV-auto; most cells
are one seed.

These are results of our reimplementation. The paper leaves several details open (the iLIDS-VID protocol, test
sampling, the reported epoch, the loss temperature, CMR sizes and initialisation, filter thresholds, the full prompts;
see [DESIGN.md](DESIGN.md)), and our captions and two of the datasets differ from the authors'. A gap below is a gap in
our reimplementation, not evidence that the paper's numbers are wrong. Corrections from the authors are welcome.

## Against the paper

| dataset | metric | CG-CLIP ours | CG-CLIP paper | TF-CLIP-style ours | TF-CLIP paper |
|---|---|---|---|---|---|
| MARS | mAP / R1 | 88.60 / 92.17 | 89.8 / 92.5 | 88.50 / 91.92 | 89.4 / 93.0 |
| iLIDS-VID, 10 splits | R1 / R5 | 92.27 ± 1.89 / 99.07 ± 0.90 | 96.7 / 99.9 | 94.67 / 100.0 (split 0) | 94.5 / 99.1 |
| DanceV-auto | mAP / R1 | 54.76 / 74.81 | 53.5 / 74.2 | 53.46 / 71.85 | 51.7 / 70.8 |
| SportsV-auto | mAP / R1 | 48.13 / 62.50 | 77.7 / 90.4 | 45.76 / 61.23 | 77.3 / 89.7 |

- **MARS**: R1 is within 0.3 of the paper, mAP is 1.2 lower. Our TF-CLIP-style model is also below TF-CLIP's
  published numbers, by 0.9 mAP and 1.1 R1. TF-CLIP has public code, so part of this gap is probably in our pipeline.
- **DanceV**: close to the paper's "MLLM only" row (Tab S.6), the setting closest to ours. The paper's main result,
  with manual annotations, is 53.8 / 76.0. Our rebuild has the paper's identity and image counts, and 12,282
  tracklets against 12,330.
- **iLIDS-VID**: 4.4 R1 below the paper. The paper does not state its protocol; ours is the 10-split mean at the last
  epoch (split std 1.9 R1; one identity is 0.67 R1). On split 0, our TF-CLIP-style model scores 94.67 against
  TF-CLIP's published 94.5, and our CG-CLIP 92.67. We do not know where the gap comes from.
- **SportsV**: not comparable. Without cross-clip player linking it has 1,280 identities instead of 513, so one
  player can carry several labels.

"TF-CLIP-style" is `configs/ablations/tfclip_like.yaml`: TF-CLIP's memory, losses and 2048-d feature, in our code.

## Ablations

Components (Tab 3), mAP / R1, paper in parentheses (SportsV-auto has different identity labels, so compare
only our own rows there):

| model | CMR | TFE | MARS | SportsV-auto | DanceV-auto |
|---|---|---|---|---|---|
| M1 baseline | | | 88.48 / 92.42 (88.5 / 91.2) | 47.22 / 62.66 (75.5 / 88.6) | 54.59 / 74.44 |
| M2 | ✓ | | | 47.06 / 63.61 (77.3 / 87.9) | |
| M3 | | ✓ | 88.56 / 92.02 (88.5 / 91.5) | 48.03 / 61.23 (76.6 / 89.0) | |
| M4 CG-CLIP | ✓ | ✓ | 88.60 / 92.17 (89.8 / 92.5) | 48.13 / 62.50 (77.7 / 90.4) | 54.76 / 74.81 |

Memory type on SportsV-auto (Tab 4), all with TFE:

| memory | ours | paper |
|---|---|---|
| image only (M3) | 48.03 / 61.23 | 76.6 / 89.0 |
| text only | 43.68 / 55.85 | 73.1 / 84.6 |
| image + text, summed | 48.18 / 61.39 | 77.2 / 87.9 |
| refined by CMR (M4) | 48.13 / 62.50 | 77.7 / 90.4 |

What holds and what does not:
- **Text-only memory is worse** (−4.4 mAP; paper −3.5): the same direction as the paper, one seed.
- **TFE**: M3 − M1 = +0.8 mAP on SportsV-auto (paper +1.1): the same direction, one seed.
- **We did not reproduce CMR's gain.** On MARS, M4 − M3 is +0.04 mAP (paper +1.3). We do not know why. Caption
  quality is an unlikely cause: better captions and the ID sentence alone score about the same, and the paper's
  Tab S.5 reports 89.5 for the ID sentence alone, so most of its gain does not depend on caption content either.
  On SportsV-auto the refined and summed memories are level, but that set cannot test this well, since one player
  can carry several labels. One lead: on MARS our memory loss falls below 0.03 by epoch 20 and to about 0.001 from
  epoch 30 (M3 and M4), so for most of training it barely moves the encoder. The loss as printed in the paper (cosine
  without a temperature, over the batch) cannot fall that low. We have not trained that form.

## Seeds

Three seeds each (1234, 1235, 1236), mAP mean ± std:

| model | DanceV-auto | SportsV-auto |
|---|---|---|
| M1 baseline | **54.95 ± 0.31** | 47.08 ± 0.46 |
| M4 CG-CLIP | 54.01 ± 0.65 | **47.99 ± 0.21** |
| TF-CLIP-style | 52.89 ± 0.50 | |

CG-CLIP beats the TF-CLIP-style model on every DanceV seed, as in the paper. It beats the M1 baseline on SportsV
(+0.9, paper +2.2), but M1 beats CG-CLIP on DanceV (+0.9; the paper reports no M1 on DanceV).

## Sensitivity runs

| change | DanceV-auto | SportsV-auto |
|---|---|---|
| TFE input detached (TF-CLIP style) | −0.76 mAP | −1.70 mAP |
| CMR output layer with 0.02 init instead of zero-init | −3.57 mAP | −2.13 mAP |

On iLIDS split 0, TF-CLIP-style logits (raw dot product, with TF-CLIP's memory settings) instead of cosine with
temperature 0.05 change nothing, so the temperature is an unlikely cause of the iLIDS gap (one split, one seed).

## Captions

In our implementation on MARS, training with Claude Haiku 5.5 captions gives 88.73 ± 0.18 mAP against 88.55 ± 0.05
with Phi-4 (3 seeds): no clear improvement, although the Haiku captions are far more accurate. The paper's Tab S.5 is
of the same order: captions add 0.3 mAP over the ID sentence alone. A memory built from the ID
sentence alone scores 88.53. With the text memory alone (`mem_text`), the ID sentence beats both caption sets:
86.38 mAP against 85.53 for Phi-4 and 85.02 for Haiku (one seed). The full study is in
[mars-captions-haiku-5-5](https://github.com/AI4F-AI4Sport/mars-captions-haiku-5-5/blob/main/STUDY.md).

## Reproduce

```bash
python scripts/train.py --config configs/<dataset>.yaml [--config configs/ablations/<ablation>.yaml] \
    --set run.seed=<seed> --name <dataset>_<ablation>_s<seed>
python scripts/summarize_runs.py --runs $CGCLIP_RUNS      # one table of every run in $CGCLIP_RUNS
```

`<dataset>` is `mars`, `ilidsvid`, `dancev` or `sportsv`. Run iLIDS once per split with `--set data.split_id=<0-9>`,
then average the splits with `scripts/aggregate_splits.py`. The ablation names follow the paper's tables:
- `m1_baseline`, `m2_cmr`, `m3_tfe`: Tab 3
- `mem_text`, `mem_naive`: Tab 4
- `fusion_a`, `fusion_b`: Tab S.3
- `cmr_blocks_<n>`: Tab S.4
- `nq_<n>`: Tab 5
- `data_frac_<n>`: Tab 6
- `text_*`: Tab S.5
