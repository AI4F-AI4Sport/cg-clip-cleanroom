"""Shared data types. Imports: stdlib + torch only (must import in the caption venv too)."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass, field, replace
from typing import Optional

import torch

INDEX_SCHEMA = "cgclip-index/1"

_INDEX_KEYS = {"schema", "dataset", "root", "split_id", "num_cams", "train_pids", "meta", "splits"}
_SPLIT_NAMES = ("train", "query", "gallery")
_TRACKLET_KEYS = {"pid", "label", "camid", "frames"}


@dataclass(frozen=True)
class Tracklet:
    frames: tuple[str, ...]  # absolute image paths after DatasetIndex.load(); temporal order
    pid: str  # canonical identity key
    label: int  # contiguous train label in [0, Y) for train tracklets; -1 for query/gallery
    camid: int  # 0-based camera id in [0, num_cams)
    tid: int  # position of this tracklet inside its split list (assigned at load)


@dataclass
class DatasetIndex:
    dataset: str  # "mars" | "ilidsvid" | "sportsv" | "dancev" | "synthetic"
    root: str  # absolute root that relative frame paths are joined to
    split_id: int
    train_pids: list[str]  # sorted ascending (python str sort); label == position
    num_cams: int
    train: list[Tracklet]
    query: list[Tracklet]
    gallery: list[Tracklet]
    meta: dict = field(default_factory=dict)  # provenance: builder name/args, counts; not hashed

    @property
    def num_classes(self) -> int:
        return len(self.train_pids)

    def save(self, path: str) -> None:
        """Write JSON Frames are stored relative to self.root. Atomic (tmp file + os.replace).
        A frame given as an absolute path must lie under self.root; a relative frame is taken as relative to it.
        The index is validated with the same rules as `load` before anything is written."""

        self._validate()
        payload = self._payload()
        payload["root"] = self.root
        payload["meta"] = self.meta
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, root_override: Optional[str] = None) -> "DatasetIndex":
        """Read JSON, join frames to (root_override or stored root), assign tid = list position.
        Validates: schema string; train labels == train_pids.index(pid); query/gallery labels == -1;
        0 <= camid < num_cams; every tracklet has >= 1 frame; train_pids sorted and unique. Raises ValueError."""

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        if not isinstance(d, dict) or set(d) != _INDEX_KEYS:
            got = sorted(d) if isinstance(d, dict) else type(d).__name__
            raise ValueError(f"{path}: index keys must be {sorted(_INDEX_KEYS)}, got {got}")
        if d["schema"] != INDEX_SCHEMA:
            raise ValueError(f"{path}: schema {d['schema']!r} != {INDEX_SCHEMA!r}")
        if set(d["splits"]) != set(_SPLIT_NAMES):
            raise ValueError(f"{path}: splits must be {list(_SPLIT_NAMES)}, got {sorted(d['splits'])}")
        root = root_override if root_override is not None else d["root"]
        splits: dict[str, list[Tracklet]] = {}
        for name in _SPLIT_NAMES:
            tracklets = []
            for pos, rec in enumerate(d["splits"][name]):
                if set(rec) != _TRACKLET_KEYS:
                    raise ValueError(f"{path}: {name}[{pos}] keys must be {sorted(_TRACKLET_KEYS)}, got {sorted(rec)}")
                frames = rec["frames"]
                if not isinstance(frames, list) or not all(isinstance(fr, str) for fr in frames):
                    raise ValueError(f"{path}: {name}[{pos}] frames must be a list of str")
                tracklets.append(
                    Tracklet(
                        frames=tuple(os.path.join(root, fr) for fr in frames),
                        pid=rec["pid"],
                        label=rec["label"],
                        camid=rec["camid"],
                        tid=pos,
                    )
                )
            splits[name] = tracklets
        index = cls(
            dataset=d["dataset"],
            root=root,
            split_id=d["split_id"],
            train_pids=list(d["train_pids"]),
            num_cams=d["num_cams"],
            train=splits["train"],
            query=splits["query"],
            gallery=splits["gallery"],
            meta=d["meta"],
        )
        index._validate()
        return index

    def content_sha256(self) -> str:
        """sha256 of json.dumps(payload_without_meta, sort_keys=True, separators=(',', ':')) using RELATIVE
        frame paths. Used as a cache key (image memory, text memory provenance).
        `root` is excluded together with `meta`, so moving / staging a dataset (data.root_override) keeps the key."""

        blob = json.dumps(self._payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def subsample_identities(self, fraction: float, seed: int) -> "DatasetIndex":
        """Paper Tab 6: keep k = max(1, round(fraction * Y)) identities chosen by random.Random(seed).sample(
        train_pids, k); keep ALL their train tracklets; relabel contiguously over sorted kept pids; query/gallery
        unchanged; meta['id_fraction'] = fraction. fraction == 1.0 returns self unchanged.
        Kept train tracklets get tid = their position in the new train list."""

        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"id fraction must be in (0, 1], got {fraction}")
        if fraction == 1.0:
            return self
        k = max(1, round(fraction * len(self.train_pids)))
        kept = sorted(random.Random(seed).sample(self.train_pids, k))
        new_label = {pid: i for i, pid in enumerate(kept)}
        train = [t for t in self.train if t.pid in new_label]
        train = [replace(t, label=new_label[t.pid], tid=pos) for pos, t in enumerate(train)]
        meta = dict(self.meta)
        meta["id_fraction"] = fraction
        return DatasetIndex(
            dataset=self.dataset,
            root=self.root,
            split_id=self.split_id,
            train_pids=kept,
            num_cams=self.num_cams,
            train=train,
            query=list(self.query),
            gallery=list(self.gallery),
            meta=meta,
        )

    def _relative(self, frame: str) -> str:
        if not os.path.isabs(frame):
            return frame
        rel = os.path.relpath(frame, self.root)
        if rel == ".." or rel.startswith(".." + os.sep):
            raise ValueError(f"frame {frame!r} is not under index root {self.root!r}")
        return rel

    def _payload(self) -> dict:
        """JSON payload without `root` and `meta`; frames relative to root."""

        splits = {
            name: [
                {"pid": t.pid, "label": t.label, "camid": t.camid, "frames": [self._relative(fr) for fr in t.frames]}
                for t in getattr(self, name)
            ]
            for name in _SPLIT_NAMES
        }
        return {
            "schema": INDEX_SCHEMA,
            "dataset": self.dataset,
            "split_id": self.split_id,
            "num_cams": self.num_cams,
            "train_pids": list(self.train_pids),
            "splits": splits,
        }

    def _validate(self) -> None:
        if len(set(self.train_pids)) != len(self.train_pids):
            raise ValueError(f"{self.dataset}: train_pids contain duplicates")
        if self.train_pids != sorted(self.train_pids):
            raise ValueError(f"{self.dataset}: train_pids are not sorted ascending")
        label_of = {pid: i for i, pid in enumerate(self.train_pids)}
        for name in _SPLIT_NAMES:
            for pos, t in enumerate(getattr(self, name)):
                where = f"{self.dataset}: {name}[{pos}] (pid {t.pid!r})"
                if len(t.frames) < 1:
                    raise ValueError(f"{where} has no frames")
                if not 0 <= t.camid < self.num_cams:
                    raise ValueError(f"{where} camid {t.camid} outside [0, {self.num_cams})")
                if name == "train":
                    if t.pid not in label_of:
                        raise ValueError(f"{where} pid is not in train_pids")
                    if t.label != label_of[t.pid]:
                        raise ValueError(f"{where} label {t.label} != train_pids position {label_of[t.pid]}")
                elif t.label != -1:
                    raise ValueError(f"{where} label {t.label} != -1")


@dataclass
class BackboneOutput:
    tokens: torch.Tensor  # (N_img, 1+P, Wv)  ln_post applied to ALL tokens; CLS at index 0
    tokens_proj: torch.Tensor  # (N_img, 1+P, E)   tokens @ proj


@dataclass
class ModelOutput:
    b: torch.Tensor  # (B, E)   TAP over T of tokens_proj[:, 0]; pre-BN
    cls768: torch.Tensor  # (B, Wv)  TAP over T of tokens[:, 0]; pre-BN (always computed)
    b_hat: Optional[torch.Tensor]  # (B, Wv)  TFE sequence feature; None iff TFE disabled
    frame_feats: Optional[torch.Tensor]  # (B, T, Wv) TFE per-frame ẑ_l; None iff TFE disabled
    cls_logits: dict[str, torch.Tensor]  # branch -> (B, Y) fp32; key "frame" -> (B*T, Y)
    triplet_feats: dict[str, torch.Tensor]  # branch -> (B, D) pre-BN (same tensors as b / b_hat / cls768)
    memory_logits: torch.Tensor  # (B, Y) fp32 (already / temperature in cosine mode)
    memory_bank: torch.Tensor  # (B, Y, E) or (1, Y, E) fp32: the bank the logits were computed against
