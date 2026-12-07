"""Zero-shot identity retrieval from captions (mars-captions-haiku-5-5/STUDY.md §4). Training venv, GPU.

How much identity does a caption set carry, before any training? Frozen OpenAI CLIP ViT-B/16 (the encoder that builds
the CG-CLIP text memory) embeds the captions (caption text only, no ID sentence) and the images (224 x 224, crop
letterboxed to a square). Two tests on the MARS train split, images always the 33,191 frames Phi-4 captioned:

  id         625-way: an identity's mean caption embedding must find the identity's mean image embedding.
  tracklet   cross-tracklet: a tracklet's mean caption embedding queries the mean image embedding of every OTHER
             tracklet; positives are the other tracklets of the same identity (queries whose identity has a single
             tracklet are dropped). Reported as R1 / mAP like ReID.

Every caption set also runs with captions shuffled across identities (a control that must fall to chance).
Identity-level bootstrap (1,000 resamples) gives 95% intervals for each set's difference against the first set.

    python scripts/caption_study/identity_retrieval.py --index IDX.json --images-from phi4_k4.jsonl \
        --set NAME=CAPTIONS.jsonl[+PARAPHRASES.jsonl] [--set ...] --out results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cgclip.captions.select_frames import relative_frame
from cgclip.clip.load import build_text, build_visual
from cgclip.clip.tokenizer import tokenize
from cgclip.config import ClipConfig
from cgclip.types import DatasetIndex

LOG = logging.getLogger("caption_study.identity_retrieval")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
SIDE = 224
BOOTSTRAP = 1000


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def letterbox(path: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    scale = SIDE / max(img.size)
    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BICUBIC)
    canvas = Image.new("RGB", (SIDE, SIDE), tuple(round(255 * m) for m in CLIP_MEAN))
    canvas.paste(img, ((SIDE - img.width) // 2, (SIDE - img.height) // 2))
    x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - torch.tensor(CLIP_MEAN)[:, None, None]) / torch.tensor(CLIP_STD)[:, None, None]


@torch.no_grad()
def embed_images(paths: list[str], device: str, batch: int = 512) -> torch.Tensor:
    visual = build_visual(ClipConfig(), SIDE, SIDE).to(device).eval()
    out = []
    pool = torch.utils.data.DataLoader(
        paths, batch_size=batch, num_workers=6, collate_fn=lambda ps: torch.stack([letterbox(p) for p in ps])
    )
    for i, x in enumerate(pool):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feat = visual(x.to(device)).tokens_proj[:, 0]
        out.append(F.normalize(feat.float(), dim=-1).cpu())
        if i % 20 == 0:
            LOG.info("images %d / %d", min((i + 1) * batch, len(paths)), len(paths))
    return torch.cat(out)


@torch.no_grad()
def embed_texts(texts: list[str], device: str, batch: int = 2048) -> torch.Tensor:
    """Unit embeddings for `texts`, each distinct string encoded once (MARS captions repeat across frames)."""

    uniq = sorted(set(texts))
    model = build_text(ClipConfig()).to(device).eval()
    feats = []
    for b0 in range(0, len(uniq), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, eos = model(tokenize(uniq[b0 : b0 + batch], 77).to(device))
        feats.append(F.normalize(eos.float(), dim=-1).cpu())
    table = torch.cat(feats)
    row = {t: i for i, t in enumerate(uniq)}
    LOG.info("texts %d (%d distinct)", len(texts), len(uniq))
    return table[torch.tensor([row[t] for t in texts])]


def mean_unit(feats: torch.Tensor, groups: list[list[int]]) -> torch.Tensor:
    return F.normalize(torch.stack([feats[g].mean(0) for g in groups]), dim=-1)


def id_scores(text_id: torch.Tensor, img_id: torch.Tensor) -> np.ndarray:
    """Per identity: rank (0 = top) of its own image prototype among all identities."""

    sim = text_id @ img_id.T
    own = sim.diag().unsqueeze(1)
    return (sim > own).sum(1).numpy()


def tracklet_scores(text_trk: torch.Tensor, img_trk: torch.Tensor, pids: list[str]) -> list[tuple[int, float]]:
    """Per query tracklet: (hit@1, average precision) against every other tracklet; None for single-tracklet ids."""

    pid_arr = np.array(pids)
    sim = (text_trk @ img_trk.T).numpy()
    res = []
    for q in range(len(pids)):
        pos = pid_arr == pid_arr[q]
        pos[q] = False
        if not pos.any():
            res.append(None)
            continue
        keep = np.ones(len(pids), dtype=bool)
        keep[q] = False
        order = np.argsort(-sim[q][keep], kind="stable")
        rel = pos[keep][order]
        hits = np.cumsum(rel)
        ap = float((hits[rel] / (np.flatnonzero(rel) + 1)).mean())
        res.append((int(rel[0]), ap))
    return res


def summarize(id_rank: np.ndarray, trk: list, id_of_trk: list[str], ids: list[str], sample: list[int]) -> dict:
    """Metrics over the identities listed in `sample` (indices into ids, with repetition for the bootstrap)."""

    r = id_rank[sample]
    by_id = defaultdict(list)
    for t, s in enumerate(trk):
        if s is not None:
            by_id[id_of_trk[t]].append(s)
    rows = [s for i in sample for s in by_id[ids[i]]]
    return {
        "id_R1": float((r < 1).mean() * 100),
        "id_R5": float((r < 5).mean() * 100),
        "id_R10": float((r < 10).mean() * 100),
        "id_MRR": float((1 / (r + 1)).mean() * 100),
        "trk_R1": float(np.mean([s[0] for s in rows]) * 100),
        "trk_mAP": float(np.mean([s[1] for s in rows]) * 100),
        "trk_queries": len(rows),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--index", required=True)
    p.add_argument("--images-from", required=True, help="captions JSONL whose images are the image side")
    p.add_argument("--set", dest="sets", action="append", required=True, help="NAME=CAPTIONS[+PARAPHRASES]")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    index = DatasetIndex.load(args.index)
    trk_of_frame, trk_pid = {}, []
    for t in index.train:
        for fr in t.frames:
            trk_of_frame[relative_frame(index, fr)] = len(trk_pid)
        trk_pid.append(t.pid)
    ids = sorted(set(trk_pid))
    id_pos = {pid: i for i, pid in enumerate(ids)}

    # Image side: the frames of --images-from, grouped per tracklet and per identity.
    frames = sorted({r["image"] for r in read_jsonl(args.images_from)})
    img = embed_images([f"{index.root}/{f}" for f in frames], args.device)
    trk_list = sorted({trk_of_frame[f] for f in frames})
    trk_row = {t: i for i, t in enumerate(trk_list)}
    g_trk = [[] for _ in trk_list]
    g_id = [[] for _ in ids]
    for i, f in enumerate(frames):
        g_trk[trk_row[trk_of_frame[f]]].append(i)
        g_id[id_pos[trk_pid[trk_of_frame[f]]]].append(i)
    img_trk, img_id = mean_unit(img, g_trk), mean_unit(img, g_id)
    trk_pids = [trk_pid[t] for t in trk_list]

    results, per_set = {}, {}
    for spec in args.sets:
        name, files = spec.split("=", 1)
        texts, owners = [], []
        for k, path in enumerate(files.split("+")):
            for r in read_jsonl(path):
                if r["ok"]:
                    texts.append(r["paraphrase"] if k else r["caption"])
                    owners.append(trk_of_frame[r["image"]])
        feats = embed_texts(texts, args.device)
        for variant in ("real", "shuffled"):
            own = list(owners)
            if variant == "shuffled":  # whole caption sets of one identity are given to another identity
                perm = ids[:]
                random.Random(0).shuffle(perm)
                remap = dict(zip(ids, perm))
                first_trk = {}
                for t, pid in enumerate(trk_pid):
                    first_trk.setdefault(pid, t)
                own = [first_trk[remap[trk_pid[t]]] for t in own]
            t_trk = [[] for _ in trk_list]
            t_id = [[] for _ in ids]
            for i, t in enumerate(own):
                if t in trk_row:
                    t_trk[trk_row[t]].append(i)
                t_id[id_pos[trk_pid[t]]].append(i)
            if variant == "real" and any(not g for g in t_trk):
                raise ValueError(f"{name}: {sum(not g for g in t_trk)} image tracklets have no caption")
            if variant == "shuffled":  # only the identity test is meaningful once captions moved to other ids
                rank = id_scores(mean_unit(feats, t_id), img_id)
                results[f"{name}/shuffled"] = {
                    "id_R1": float((rank < 1).mean() * 100),
                    "id_MRR": float((1 / (rank + 1)).mean() * 100),
                }
                continue
            rank = id_scores(mean_unit(feats, t_id), img_id)
            trk = tracklet_scores(mean_unit(feats, t_trk), img_trk, trk_pids)
            per_set[name] = (rank, trk)
            results[name] = summarize(rank, trk, trk_pids, ids, list(range(len(ids))))
            results[name]["texts"] = len(texts)
        LOG.info("%s: %s", name, results[name])

    # Paired identity bootstrap of every set against the first one.
    base = args.sets[0].split("=", 1)[0]
    rng = np.random.default_rng(0)
    for name in per_set:
        if name == base:
            continue
        diffs = defaultdict(list)
        for _ in range(BOOTSTRAP):
            sample = list(rng.integers(0, len(ids), len(ids)))
            a = summarize(*per_set[name], trk_pids, ids, sample)
            b = summarize(*per_set[base], trk_pids, ids, sample)
            for k in ("id_R1", "id_MRR", "trk_R1", "trk_mAP"):
                diffs[k].append(a[k] - b[k])
        results[f"{name}-minus-{base}"] = {
            k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in diffs.items()
        }
    results["_meta"] = {
        "images": len(frames),
        "tracklets": len(trk_list),
        "identities": len(ids),
        "chance_id_R1": 100 / len(ids),
        "encoder": "OpenAI CLIP ViT-B/16, 224x224 letterbox",
    }
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
