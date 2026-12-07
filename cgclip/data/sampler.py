"""PK identity sampler."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterator, Optional, Sequence

import numpy as np
from torch.utils.data import Sampler


class RandomIdentitySampler(Sampler[int]):
    """Yields dataset indices in blocks of `batch_size` = P labels x K (`num_instances`) indices each.

    One pass: per label (ascending), its indices are shuffled (fewer than K: K drawn with replacement), chunked into
    groups of K (remainder dropped); while >= P labels still have groups, P distinct labels are sampled and one
    group of each is emitted. With `iters_per_epoch`, fresh passes are concatenated until
    iters_per_epoch * batch_size indices and truncated. Randomness: random.Random(seed * 1000003 + epoch) and
    numpy.random.default_rng(same), so the order depends only on (seed, epoch)."""

    def __init__(
        self, labels: Sequence[int], batch_size: int, num_instances: int, seed: int, iters_per_epoch: Optional[int]
    ) -> None:
        if num_instances < 1 or batch_size % num_instances != 0:
            raise ValueError(f"batch_size {batch_size} must be a positive multiple of num_instances {num_instances}")
        if iters_per_epoch is not None and iters_per_epoch < 1:
            raise ValueError(f"iters_per_epoch must be None or >= 1, got {iters_per_epoch}")
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = batch_size // num_instances
        self.seed = seed
        self.iters_per_epoch = iters_per_epoch
        self.epoch = 0
        self.index_dict: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            self.index_dict[int(label)].append(idx)
        self.labels = sorted(self.index_dict)
        if len(self.labels) < self.num_pids_per_batch:
            raise ValueError(
                f"{len(self.labels)} distinct labels < P = batch_size / num_instances = {self.num_pids_per_batch}"
            )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _one_pass(self, rng: random.Random, np_rng: np.random.Generator) -> list[int]:
        k = self.num_instances
        groups: dict[int, list[list[int]]] = {}
        for label in self.labels:
            idxs = list(self.index_dict[label])
            if len(idxs) < k:
                idxs = [int(i) for i in np_rng.choice(idxs, size=k, replace=True)]
            else:
                rng.shuffle(idxs)
            groups[label] = [idxs[i : i + k] for i in range(0, len(idxs) - len(idxs) % k, k)]
        available = list(self.labels)
        out: list[int] = []
        while len(available) >= self.num_pids_per_batch:
            for label in rng.sample(available, self.num_pids_per_batch):
                out.extend(groups[label].pop(0))
                if not groups[label]:
                    available.remove(label)
        return out

    def __iter__(self) -> Iterator[int]:
        seed = self.seed * 1000003 + self.epoch
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        if self.iters_per_epoch is None:
            return iter(self._one_pass(rng, np_rng))
        target = self.iters_per_epoch * self.batch_size
        out: list[int] = []
        while len(out) < target:
            out.extend(self._one_pass(rng, np_rng))
        return iter(out[:target])

    def __len__(self) -> int:
        """Exact number of indices `__iter__` yields this epoch (a full pass stops once fewer than P identities have
        tracklets left, so its length depends on the epoch's shuffle)."""

        if self.iters_per_epoch is not None:
            return self.iters_per_epoch * self.batch_size
        return sum(1 for _ in self.__iter__())
