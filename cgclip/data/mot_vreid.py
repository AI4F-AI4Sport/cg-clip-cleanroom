"""SportsMOT / DanceTrack -> video ReID crops + index (identity = video + track; see docs/DATA.md).

Identity = (sequence, track_id). Tracklets: boxes with h >= min_height and a non-degenerate clamped crop, sorted by
frame, broken where the frame difference to the previous kept box exceeds max_gap, cut into consecutive chunks of
<= chunk_len. Crops are resized to 128x256 (PIL bilinear) and saved as JPEG. Work is distributed by sequence over
`workers` processes; each frame is decoded once and all its crops are cut from it. A finished sequence leaves
`.done.json` next to its crops (build parameters + its tracklets), so an interrupted build resumes per sequence."""

from __future__ import annotations

import configparser
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Optional, Sequence

from PIL import Image

from cgclip.types import DatasetIndex, Tracklet

SOURCES = {
    "sportsmot": {"dataset": "sportsv", "splits": {"train": ("train",), "val": ("val",)}},
    "dancetrack": {"dataset": "dancev", "splits": {"train": ("train1", "train2"), "val": ("val",)}},
}
CROP_SIZE = (128, 256)  # PIL (width, height)
DONE_MARKER = ".done.json"
NUM_CAMS = 2  # eval protocol: query camid 0, gallery camid 1 (train camid 0)


def crop_box(x: float, y: float, w: float, h: float, im_w: int, im_h: int) -> Optional[tuple[int, int, int, int]]:
    """GT box -> (left, top, right, bottom) rounded and clamped to the image; None if the clamped box is empty."""

    left = max(0, round(x))
    top = max(0, round(y))
    right = min(im_w, round(x + w))
    bottom = min(im_h, round(y + h))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def split_runs(frames: Sequence[int], max_gap: int, chunk_len: int) -> list[list[int]]:
    """Strictly increasing frame numbers -> runs broken where frames[i] - frames[i-1] > max_gap, each run cut into
    consecutive chunks of <= chunk_len (the last chunk may be shorter)."""

    if max_gap < 1 or chunk_len < 1:
        raise ValueError(f"max_gap and chunk_len must be >= 1, got {max_gap}, {chunk_len}")
    runs: list[list[int]] = []
    for i, f in enumerate(frames):
        if i > 0 and f <= frames[i - 1]:
            raise ValueError(f"frames must be strictly increasing, got {frames[i - 1]} then {f}")
        if i == 0 or f - frames[i - 1] > max_gap:
            runs.append([])
        runs[-1].append(f)
    return [run[k : k + chunk_len] for run in runs for k in range(0, len(run), chunk_len)]


def train_split(entries: Sequence[tuple[str, int, tuple[str, ...]]]) -> tuple[list[str], list[Tracklet]]:
    """[(pid, start, frames)] -> (sorted train pids, train tracklets ordered by (pid, start), camid 0)."""

    pids = sorted({pid for pid, _, _ in entries})
    label_of = {pid: i for i, pid in enumerate(pids)}
    ordered = sorted(entries, key=lambda e: (e[0], e[1]))
    return pids, [Tracklet(frames=f, pid=p, label=label_of[p], camid=0, tid=i) for i, (p, _, f) in enumerate(ordered)]


def eval_split(entries: Sequence[tuple[str, int, tuple[str, ...]]]) -> tuple[list[Tracklet], list[Tracklet]]:
    """[(pid, start, frames)] -> (query, gallery): per pid the tracklet with the earliest start is the query
    (camid 0), the rest are gallery (camid 1), pooled over all sequences; both ordered by (pid, start)."""

    ordered = sorted(entries, key=lambda e: (e[0], e[1]))
    query: list[Tracklet] = []
    gallery: list[Tracklet] = []
    seen: set[str] = set()
    for pid, start, frames in ordered:
        if pid in seen:
            gallery.append(Tracklet(frames=frames, pid=pid, label=-1, camid=1, tid=len(gallery)))
        else:
            seen.add(pid)
            query.append(Tracklet(frames=frames, pid=pid, label=-1, camid=0, tid=len(query)))
    return query, gallery


def save_crop(img: Image.Image, box: tuple[int, int, int, int], path: str, jpeg_quality: int) -> None:
    img.crop(box).resize(CROP_SIZE, Image.Resampling.BILINEAR).save(path, format="JPEG", quality=jpeg_quality)


def read_seqinfo(path: str) -> tuple[int, int]:
    """seqinfo.ini -> (imWidth, imHeight)."""

    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing {path}")
    parser = configparser.ConfigParser()
    parser.read(path)
    if "Sequence" not in parser:
        raise ValueError(f"{path}: no [Sequence] section")
    return int(parser["Sequence"]["imWidth"]), int(parser["Sequence"]["imHeight"])


def read_gt(path: str) -> dict[int, list[tuple[int, float, float, float, float]]]:
    """MOT gt.txt rows `frame,id,x,y,w,h,conf,...` -> {track_id: [(frame, x, y, w, h)]}. Rows must have conf 1
    (SportsMOT / DanceTrack mark every GT box 1); duplicate (frame, id) rows raise."""

    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing {path}")
    tracks: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    seen: set[tuple[int, int]] = set()
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            cols = line.split(",")
            if len(cols) < 7:
                raise ValueError(f"{path}:{lineno}: expected >= 7 columns, got {len(cols)}")
            frame, track_id = int(float(cols[0])), int(float(cols[1]))
            if float(cols[6]) != 1.0:
                raise ValueError(f"{path}:{lineno}: conf flag {cols[6]} != 1 (ignore-boxes are not expected)")
            if frame < 1 or track_id < 0:
                raise ValueError(f"{path}:{lineno}: invalid frame {frame} / track id {track_id}")
            if (frame, track_id) in seen:
                raise ValueError(f"{path}:{lineno}: duplicate box for frame {frame}, track {track_id}")
            seen.add((frame, track_id))
            tracks[track_id].append((frame, float(cols[2]), float(cols[3]), float(cols[4]), float(cols[5])))
    return tracks


def list_frame_images(img_dir: str) -> dict[int, str]:
    """img1/ -> {frame number: file name} for numeric *.jpg names (6 digits in SportsMOT, 8 in DanceTrack)."""

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"missing {img_dir}")
    out: dict[int, str] = {}
    for name in os.listdir(img_dir):
        stem, ext = os.path.splitext(name)
        if ext.lower() != ".jpg":
            continue
        if not stem.isdigit():
            raise ValueError(f"{img_dir}: non-numeric frame file {name!r}")
        frame = int(stem)
        if frame in out:
            raise ValueError(f"{img_dir}: frame {frame} appears twice ({out[frame]!r}, {name!r})")
        out[frame] = name
    return out


@dataclass(frozen=True)
class SeqJob:
    split: str  # "train" | "val"
    seq: str
    seq_dir: str
    out_root: str
    min_height: float
    max_gap: int
    chunk_len: int
    jpeg_quality: int

    def params(self) -> dict:
        return {
            "min_height": self.min_height,
            "max_gap": self.max_gap,
            "chunk_len": self.chunk_len,
            "jpeg_quality": self.jpeg_quality,
            "crop_size": list(CROP_SIZE),
            "seq_dir": self.seq_dir,
        }


def process_sequence(job: SeqJob) -> dict:
    """Crop one sequence. Returns {"split", "seq", "tracklets": [{"track_id", "start", "frames": [rel]}],
    "stats": {...}}; reuses a matching `.done.json`, raises if one exists with different parameters."""

    rel_seq = os.path.join("crops", job.split, job.seq)
    marker = os.path.join(job.out_root, rel_seq, DONE_MARKER)
    if os.path.isfile(marker):
        with open(marker, "r", encoding="utf-8") as f:
            done = json.load(f)
        if done["params"] != job.params():
            raise ValueError(
                f"{marker} was built with {done['params']}, current parameters {job.params()}; "
                f"delete {os.path.join(job.out_root, 'crops')} to rebuild"
            )
        return done["result"]

    im_w, im_h = read_seqinfo(os.path.join(job.seq_dir, "seqinfo.ini"))
    tracks = read_gt(os.path.join(job.seq_dir, "gt", "gt.txt"))
    images = list_frame_images(os.path.join(job.seq_dir, "img1"))
    stats = {"boxes_total": 0, "dropped_small": 0, "dropped_degenerate": 0}
    tracklets = []
    frame_jobs: dict[int, list[tuple[tuple[int, int, int, int], str]]] = defaultdict(list)
    for track_id in sorted(tracks):
        boxes: dict[int, tuple[int, int, int, int]] = {}
        for frame, x, y, w, h in tracks[track_id]:
            stats["boxes_total"] += 1
            if h < job.min_height:
                stats["dropped_small"] += 1
                continue
            box = crop_box(x, y, w, h, im_w, im_h)
            if box is None:
                stats["dropped_degenerate"] += 1
                continue
            boxes[frame] = box
        for run in split_runs(sorted(boxes), job.max_gap, job.chunk_len):
            rels = [os.path.join(rel_seq, f"{track_id:04d}", f"{frame:06d}.jpg") for frame in run]
            tracklets.append({"track_id": track_id, "start": run[0], "frames": rels})
            for frame, rel in zip(run, rels):
                frame_jobs[frame].append((boxes[frame], rel))
    for track_id in {t["track_id"] for t in tracklets}:
        os.makedirs(os.path.join(job.out_root, rel_seq, f"{track_id:04d}"), exist_ok=True)
    for frame in sorted(frame_jobs):
        if frame not in images:
            raise FileNotFoundError(f"{job.seq_dir}: no image for GT frame {frame}")
        with Image.open(os.path.join(job.seq_dir, "img1", images[frame])) as src:
            img = src.convert("RGB")
        if img.size != (im_w, im_h):
            raise ValueError(f"{job.seq_dir}: frame {frame} is {img.size}, seqinfo says {(im_w, im_h)}")
        for box, rel in frame_jobs[frame]:
            save_crop(img, box, os.path.join(job.out_root, rel), job.jpeg_quality)
    stats.update(
        {
            "ids": len({t["track_id"] for t in tracklets}),
            "tracklets": len(tracklets),
            "images": sum(len(t["frames"]) for t in tracklets),
        }
    )
    result = {"split": job.split, "seq": job.seq, "tracklets": tracklets, "stats": stats}
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    tmp = marker + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"params": job.params(), "result": result}, f)
    os.replace(tmp, marker)
    return result


def _sequence_jobs(
    source: str,
    raw_root: str,
    out_root: str,
    min_height: float,
    max_gap: int,
    chunk_len: int,
    jpeg_quality: int,
    max_seqs: Optional[int],
) -> list[SeqJob]:
    jobs = []
    for split, parts in SOURCES[source]["splits"].items():
        seqs: list[tuple[str, str]] = []
        for part in parts:
            part_dir = os.path.join(raw_root, part)
            if not os.path.isdir(part_dir):
                raise FileNotFoundError(f"{source}: split folder missing: {part_dir}")
            seqs.extend(
                (name, os.path.join(part_dir, name))
                for name in os.listdir(part_dir)
                if os.path.isdir(os.path.join(part_dir, name))
            )
        names = [name for name, _ in seqs]
        if len(set(names)) != len(names):
            raise ValueError(f"{source}: duplicate sequence names across {parts}")
        if not seqs:
            raise ValueError(f"{source}: no sequences in {[os.path.join(raw_root, p) for p in parts]}")
        seqs.sort()
        if max_seqs is not None:
            seqs = seqs[:max_seqs]
        jobs.extend(
            SeqJob(
                split=split,
                seq=name,
                seq_dir=path,
                out_root=out_root,
                min_height=min_height,
                max_gap=max_gap,
                chunk_len=chunk_len,
                jpeg_quality=jpeg_quality,
            )
            for name, path in seqs
        )
    return jobs


def _run_jobs(jobs: list[SeqJob], workers: int) -> list[dict]:
    """Largest gt.txt first (load balance); results come back sorted by (split, seq)."""

    order = sorted(jobs, key=lambda j: -os.path.getsize(os.path.join(j.seq_dir, "gt", "gt.txt")))
    results = []
    if workers == 1:
        for n, job in enumerate(order, 1):
            results.append(process_sequence(job))
            _log_progress(n, len(order), results[-1])
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        try:
            futures = [pool.submit(process_sequence, job) for job in order]
            for n, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                _log_progress(n, len(order), results[-1])
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    return sorted(results, key=lambda r: (r["split"], r["seq"]))


def _log_progress(n: int, total: int, result: dict) -> None:
    s = result["stats"]
    print(
        f"[mot_vreid] {n}/{total} {result['split']}/{result['seq']}: {s['tracklets']} tracklets, {s['images']} images",
        flush=True,
    )


def _write_json(obj: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def build_mot_vreid(
    source: str,
    raw_root: str,
    out_root: str,
    min_height: float,
    max_gap: int,
    chunk_len: int,
    workers: int,
    jpeg_quality: int = 95,
    max_seqs: Optional[int] = None,
) -> DatasetIndex:
    """Builds crops under out_root/crops/<split>/<seq>/<track:04d>/<frame:06d>.jpg, writes
    out_root/cgclip_index.json (dataset "sportsv" | "dancev") and out_root/build_stats.json, returns the index.
    Train split -> train (labels over sorted pids f"{seq}:{track_id}", camid 0); val split -> query/gallery
    (`eval_split`). sportsmot: raw/train, raw/val; dancetrack: raw/train1 + raw/train2, raw/val."""

    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {sorted(SOURCES)}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if min_height < 0:
        raise ValueError(f"min_height must be >= 0, got {min_height}")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError(f"jpeg_quality must be in 1..100, got {jpeg_quality}")
    if max_seqs is not None and max_seqs < 1:
        raise ValueError(f"max_seqs must be None or >= 1, got {max_seqs}")
    out_root = os.path.abspath(out_root)
    raw_root = os.path.abspath(raw_root)
    jobs = _sequence_jobs(source, raw_root, out_root, min_height, max_gap, chunk_len, jpeg_quality, max_seqs)
    results = _run_jobs(jobs, workers)

    entries: dict[str, list[tuple[str, int, tuple[str, ...]]]] = {"train": [], "val": []}
    split_stats: dict[str, dict] = {}
    for split in entries:
        rs = [r for r in results if r["split"] == split]
        for r in rs:
            entries[split].extend(
                (f"{r['seq']}:{t['track_id']}", t["start"], tuple(t["frames"])) for t in r["tracklets"]
            )
        split_stats[split] = {
            key: sum(r["stats"][key] for r in rs)
            for key in ("ids", "tracklets", "images", "boxes_total", "dropped_small", "dropped_degenerate")
        }
        split_stats[split]["sequences"] = len(rs)
    train_pids, train = train_split(entries["train"])
    query, gallery = eval_split(entries["val"])
    params = {
        "source": source,
        "raw_root": raw_root,
        "min_height": min_height,
        "max_gap": max_gap,
        "chunk_len": chunk_len,
        "jpeg_quality": jpeg_quality,
        "max_seqs": max_seqs,
        "crop_size": list(CROP_SIZE),
    }
    stats = {
        "params": params,
        "splits": split_stats,
        "query": len(query),
        "gallery": len(gallery),
        "val_single_tracklet_ids": len(query) - len({t.pid for t in gallery}),
    }
    index = DatasetIndex(
        dataset=SOURCES[source]["dataset"],
        root=out_root,
        split_id=0,
        train_pids=train_pids,
        num_cams=NUM_CAMS,
        train=train,
        query=query,
        gallery=gallery,
        meta={"builder": "mot_vreid", "params": params, "counts": split_stats},
    )
    index.save(os.path.join(out_root, "cgclip_index.json"))
    _write_json(stats, os.path.join(out_root, "build_stats.json"))
    return index
