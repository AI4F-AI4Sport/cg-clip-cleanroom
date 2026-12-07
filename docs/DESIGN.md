# Design notes

The authors have not published code, so this is a reconstruction from the paper. Where the paper is silent we
followed the public TF-CLIP code, the closest method with code. The authors' choices may differ from ours, and any of
ours may explain a gap. This page lists the choices that change results. Each one is a config value, so you can
switch it.

## Architecture

| question | our choice | why |
|---|---|---|
| TFE width | 768, on the `ln_post` tokens before the projection | 768 matches the paper's 12.4M parameters and 2.3 GMAC |
| TFE spatial encoder | one block: cross-attention, then self-attention, then FFN, run per frame | needed to match the GMAC count |
| Eq. 7 as printed, `LN(Q_a, Z, Z)` | `Q_a + CrossAttn(LN(Q_a), LN(Z), LN(Z))`, no FFN | our reading; TF-CLIP's TMD normalises q, k and v |
| TFE input | **not detached** from the backbone | the paper says the losses update the encoder and the TFE; +0.8 mAP on DanceV, +1.7 on SportsV |
| CMR width and heads | 512 (CLIP projected space), 8 heads, dropout 0.1 | the paper gives none; sizes from TF-CLIP's SSP, the closest public module |
| CMR keys/values | each tracklet's own 129 tokens, so every tracklet gets its own refined memory | F̂ is written per sequence in the paper |
| CMR output layer | zero-initialised, so the refined memory starts equal to the image memory | our choice, not in the paper. With our unit-norm image memory, the usual 0.02 init makes the text term 10x the image term and costs 3.6 mAP on DanceV and 2.1 on SportsV. The paper reports gains without such a step, so our CMR may differ from the authors' |
| Camera embedding (SIE) | on for MARS and iLIDS, off for SportsV and DanceV | TF-CLIP uses it; the MOT-built datasets have no cameras |

## Memories and losses

| question | our choice | why |
|---|---|---|
| Image memory init | frozen CLIP, dense clips, mean per identity, computed once | Eq. 1 and TF-CLIP's init loop |
| Momentum update | hardest sample per identity, `M <- 0.2 M + 0.8 x`, renormalised | PCL-CLIP's `CM_Hard`, momentum from Tab S.7 |
| Similarity in L_v2rm | cosine over all identities, temperature 0.05 | the paper prints cosine without a temperature; 0.05 is the PCL convention. TF-CLIP-style logits scored the same on one iLIDS split |
| Eq. 2 denominator | softmax over all memory rows; the paper prints a sum over the batch tracklets | the printed form does not fit our per-tracklet refined memories; PCL-CLIP and TF-CLIP code also use all rows. The printed form is `memory.denominator=batch` with `model.cmr.kv_mode=batch`; we have not trained it |
| CE / triplet | BNNeck per branch, label smoothing 0.1, batch-hard triplet (margin 0.3) on cosine distance | TF-CLIP heads; the paper asks for cosine distance |
| Text memory | frozen CLIP text tower; each caption ends with "The person's ID is N." | Tab S.5 best row; the ID sentence is never truncated |

## Training and evaluation

| question | our choice | why |
|---|---|---|
| Optimiser | Adam, lr 5e-6, 10-epoch warmup, x0.1 at the milestones, bias lr x2, b̂ classifier lr x10 | Tab S.7 plus TF-CLIP's parameter groups |
| Precision | bf16 autocast, fp32 memories and losses | an A100; fp16 rounds updates at lr 5e-6 |
| Test sampling | every frame, in 8-frame clips, features averaged | the paper does not say; dense, as in TF-CLIP |
| Test feature | `cat[b, b̂]`, 1280-d, before BN, cosine | paper §3.4 |
| Reported epoch | the last one; the best-on-test epoch is logged and flagged | no selection on the test set; the paper does not say which epoch it reports |
| MARS gallery | query + gallery, same-identity same-camera removed | TF-CLIP's evaluator |
| iLIDS-VID | mean over the 10 standard 150/150 splits, test = first half of each split row, 150 iterations per epoch | the paper does not say. Torchreid's orientation; TF-CLIP's code trains on the first half |

## Where we could not follow the paper

- **SportsVReID and DanceVReID are not public** (checked December 2026). We rebuild them from SportsMOT and
  DanceTrack with identity = (video, track). The paper gives no filter thresholds; ours (a 48 px minimum height on
  SportsMOT, a new tracklet after a 10-frame gap) were chosen to approach its Table 1. DanceV has the paper's 692
  identities and 574,078 images, and 12,282 tracklets against its 12,330. The authors linked SportsV players across
  clips by hand, which we cannot do: ours has 1,280 identities against 513, so only differences between our own runs
  mean anything there.
- **No manual annotations.** All captions come from the MLLM, closest to the paper's Tab S.6 "MLLM only" setting.
  Our prompts and caption counts differ.
- **Fewer captions.** The paper captions every MARS and iLIDS image. We caption 4 frames per tracklet on MARS,
  SportsV and DanceV, and every iLIDS frame. MARS adds 2 paraphrases per caption.
- **Prompts.** The pedestrian prompt is the sample printed in the paper's appendix, plus one line; the full few-shot
  prompts are not public. The sports and dance prompts are ours: our first few-shot versions made Phi-4 copy the
  example sentences, so they use a slot template.
