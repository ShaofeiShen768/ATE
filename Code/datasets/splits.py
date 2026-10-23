from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from torch.utils.data import Dataset


@dataclass(frozen=True)
class ForgetRetainSplit:
    forget_indices: List[int]
    retain_indices: List[int]


def _get_targets(dataset: Dataset) -> np.ndarray:
    if hasattr(dataset, "targets"):
        return np.asarray(getattr(dataset, "targets"), dtype=np.int64)
    if hasattr(dataset, "labels"):
        return np.asarray(getattr(dataset, "labels"), dtype=np.int64)
    raise AttributeError("Dataset must have .targets or .labels")


def make_split(
    dataset: Dataset,
    forget_mode: str,
    forget_ratio: float,
    forget_classes: Optional[Sequence[int]],
    seed: int,
) -> ForgetRetainSplit:
    n = len(dataset)
    rng = np.random.default_rng(42)

    if forget_mode == "random":
        k = int(round(n * float(forget_ratio)))
        k = max(1, min(k, n - 1))
        forget_indices = rng.choice(n, size=k, replace=False).tolist()
        retain_set = sorted(set(range(n)) - set(forget_indices))
        return ForgetRetainSplit(forget_indices=sorted(forget_indices), retain_indices=retain_set)

    if forget_mode == "class":
        if not forget_classes:
            raise ValueError("forget_mode=class requires non-empty forget_classes")
        y = _get_targets(dataset)
        mask = np.zeros(n, dtype=bool)
        for c in forget_classes:
            mask |= (y == int(c))
        forget_indices = np.where(mask)[0].tolist()
        retain_indices = np.where(~mask)[0].tolist()
        if len(forget_indices) == 0 or len(retain_indices) == 0:
            raise ValueError("Class split resulted in empty forget/retain set. Check classes.")
        return ForgetRetainSplit(forget_indices=forget_indices, retain_indices=retain_indices)

    raise ValueError("forget_mode must be in {random, class}")


def save_split(path: str, split: ForgetRetainSplit, meta: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"forget_indices": split.forget_indices, "retain_indices": split.retain_indices, "meta": meta}, f)


def load_split(path: str) -> ForgetRetainSplit:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return ForgetRetainSplit(forget_indices=list(payload["forget_indices"]), retain_indices=list(payload["retain_indices"]))
