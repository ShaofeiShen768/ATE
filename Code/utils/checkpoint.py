from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch


@dataclass
class Checkpoint:
    model_state: Dict[str, Any]
    optim_state: Optional[Dict[str, Any]] = None
    sched_state: Optional[Dict[str, Any]] = None
    epoch: int = 0
    best_metric: Optional[float] = None
    meta: Optional[Dict[str, Any]] = None


def save_checkpoint(path: str, ckpt: Checkpoint) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state": ckpt.model_state,
            "optim_state": ckpt.optim_state,
            "sched_state": ckpt.sched_state,
            "epoch": ckpt.epoch,
            "best_metric": ckpt.best_metric,
            "meta": ckpt.meta or {},
        },
        path,
    )


def load_checkpoint(path: str, map_location: str = "cpu") -> Checkpoint:
    payload = torch.load(path, map_location=map_location)
    return Checkpoint(
        model_state=payload["model_state"],
        optim_state=payload.get("optim_state"),
        sched_state=payload.get("sched_state"),
        epoch=int(payload.get("epoch", 0)),
        best_metric=payload.get("best_metric"),
        meta=payload.get("meta", {}),
    )
