# unlearn/lira.py
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from train import train_one_epoch


class IndexWrapper(Dataset):
    """Return (x, y, idx) where idx is the original index in base dataset."""
    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx: int):
        x, y = self.base[idx]
        return x, int(y), int(idx)


@dataclass
class LiRAGaussian:
    mu_in: float
    std_in: float
    mu_out: float
    std_out: float
    meta: Dict


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Fast ROC-AUC via Mann–Whitney U / rank statistic.
    y_true: {0,1}
    """
    y_true = y_true.astype(np.int64)
    y_score = y_score.astype(np.float64)
    n = y_true.shape[0]
    if n == 0:
        return float("nan")
    n_pos = int(y_true.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score)  # ascending
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)

    sum_pos = ranks[y_true == 1].sum()
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


@torch.no_grad()
def _per_sample_losses_with_idx(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """
    loader yields (x, y, idx)
    return losses (N,), idxs (N,)
    """
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="none")
    all_losses = []
    all_idxs = []
    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        y = torch.as_tensor(y, device=device)
        logits = model(x)
        loss = ce(logits, y).detach().cpu()
        all_losses.append(loss)
        all_idxs.append(torch.as_tensor(idx).cpu())
    losses = torch.cat(all_losses, dim=0).numpy()
    idxs = torch.cat(all_idxs, dim=0).numpy()
    return losses, idxs


def _logpdf_normal(x: np.ndarray, mu: float, std: float, eps: float = 1e-12) -> np.ndarray:
    std = max(float(std), eps)
    return -0.5 * ((x - mu) / std) ** 2 - np.log(std) - 0.5 * np.log(2.0 * np.pi)


def _scores_from_gaussian(losses: np.ndarray, g: LiRAGaussian) -> np.ndarray:
    # LiRA-style score: log p(loss|in) - log p(loss|out)
    return _logpdf_normal(losses, g.mu_in, g.std_in) - _logpdf_normal(losses, g.mu_out, g.std_out)


def fit_lira_global_gaussian(
    *,
    train_ds: Dataset,
    build_shadow_model: Callable[[], nn.Module],
    device: torch.device,
    out_cache_path: str,
    shadows: int = 4,
    shadow_epochs: int = 3,
    shadow_subset_ratio: float = 0.5,
    fit_max: int = 5000,
    batch_size: int = 128,
    num_workers: int = 2,
    lr: float = 0.05,
    wd: float = 5e-4,
    seed: int = 0,
    force_recompute: bool = False,
) -> Tuple[LiRAGaussian, float]:
    """
    Train S shadow models on random subsets of train set.
    Collect per-sample losses on a random fit subset, split into in/out by membership.
    Fit global Gaussian for in vs out.
    Returns (Gaussian params, fit_time_sec).
    """
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(out_cache_path), exist_ok=True)

    if (not force_recompute) and os.path.exists(out_cache_path):
        payload = torch.load(out_cache_path, map_location="cpu")
        g = LiRAGaussian(
            mu_in=float(payload["mu_in"]),
            std_in=float(payload["std_in"]),
            mu_out=float(payload["mu_out"]),
            std_out=float(payload["std_out"]),
            meta=dict(payload.get("meta", {})),
        )
        return g, time.perf_counter() - t0

    rng = np.random.default_rng(seed)
    n_train = len(train_ds)
    idx_train = np.arange(n_train)

    idxwrap = IndexWrapper(train_ds)

    in_losses_all = []
    out_losses_all = []

    k_in = int(round(n_train * float(shadow_subset_ratio)))
    k_in = max(1, min(k_in, n_train - 1))
    fit_k = min(int(fit_max), n_train)
    fit_idx = rng.choice(idx_train, size=fit_k, replace=False).tolist()
    fit_loader = DataLoader(
        Subset(idxwrap, fit_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    for s in range(int(shadows)):
        shadow = build_shadow_model().to(device)
        # shadow training subset
        in_idx = rng.choice(idx_train, size=k_in, replace=False).tolist()
        in_set = set(in_idx)

        train_loader = DataLoader(
            Subset(train_ds, in_idx),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        opt = torch.optim.SGD(shadow.parameters(), lr=lr, momentum=0.9, weight_decay=wd)

        for _ in range(int(shadow_epochs)):
            train_one_epoch(shadow, train_loader, opt, device=device)

        # collect losses on fit subset + split by membership
        losses, idxs = _per_sample_losses_with_idx(shadow, fit_loader, device=device)
        mem = np.array([1 if int(i) in in_set else 0 for i in idxs], dtype=np.int64)
        in_losses_all.append(losses[mem == 1])
        out_losses_all.append(losses[mem == 0])

        del shadow
        torch.cuda.empty_cache()

    in_losses = np.concatenate(in_losses_all, axis=0) if len(in_losses_all) else np.array([], dtype=np.float64)
    out_losses = np.concatenate(out_losses_all, axis=0) if len(out_losses_all) else np.array([], dtype=np.float64)

    # robust std
    eps = 1e-6
    mu_in = float(in_losses.mean()) if in_losses.size else 0.0
    mu_out = float(out_losses.mean()) if out_losses.size else 0.0
    std_in = float(in_losses.std() + eps) if in_losses.size else 1.0
    std_out = float(out_losses.std() + eps) if out_losses.size else 1.0

    g = LiRAGaussian(
        mu_in=mu_in,
        std_in=std_in,
        mu_out=mu_out,
        std_out=std_out,
        meta={
            "shadows": int(shadows),
            "shadow_epochs": int(shadow_epochs),
            "shadow_subset_ratio": float(shadow_subset_ratio),
            "fit_max": int(fit_max),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "wd": float(wd),
            "seed": int(seed),
        },
    )

    torch.save(
        {"mu_in": g.mu_in, "std_in": g.std_in, "mu_out": g.mu_out, "std_out": g.std_out, "meta": g.meta},
        out_cache_path,
    )
    return g, time.perf_counter() - t0


def eval_lira_forget_retain_vs_test(
    *,
    model: nn.Module,
    device: torch.device,
    g: LiRAGaussian,
    train_ds: Dataset,
    test_ds: Dataset,
    forget_indices: Sequence[int],
    retain_indices: Sequence[int],
    eval_max: int = 2000,
    batch_size: int = 256,
    num_workers: int = 2,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Compute AUC for:
      - forget (pos) vs test (neg)
      - retain (pos) vs test (neg)
    using LiRA-style score from global Gaussian.
    """
    rng = np.random.default_rng(seed)

    idxwrap_train = IndexWrapper(train_ds)
    idxwrap_test = IndexWrapper(test_ds)

    def _sample(indices: Sequence[int]) -> list[int]:
        indices = list(indices)
        if len(indices) <= eval_max:
            return indices
        return rng.choice(np.array(indices), size=eval_max, replace=False).tolist()

    forget_idx = _sample(forget_indices)
    retain_idx = _sample(retain_indices)

    # match test negatives size
    test_all = np.arange(len(test_ds))
    test_forget = rng.choice(test_all, size=min(len(forget_idx), eval_max, len(test_ds)), replace=False).tolist()
    test_retain = rng.choice(test_all, size=min(len(retain_idx), eval_max, len(test_ds)), replace=False).tolist()

    def _scores_for_subset(subset: Subset) -> np.ndarray:
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        losses, _ = _per_sample_losses_with_idx(model, loader, device=device)
        return _scores_from_gaussian(losses, g)

    # Forget vs Test
    s_f_pos = _scores_for_subset(Subset(idxwrap_train, forget_idx))
    s_f_neg = _scores_for_subset(Subset(idxwrap_test, test_forget))
    y_f = np.concatenate([np.ones_like(s_f_pos), np.zeros_like(s_f_neg)])
    sc_f = np.concatenate([s_f_pos, s_f_neg])
    auc_forget = _roc_auc(y_f, sc_f)

    # Retain vs Test
    s_r_pos = _scores_for_subset(Subset(idxwrap_train, retain_idx))
    s_r_neg = _scores_for_subset(Subset(idxwrap_test, test_retain))
    y_r = np.concatenate([np.ones_like(s_r_pos), np.zeros_like(s_r_neg)])
    sc_r = np.concatenate([s_r_pos, s_r_neg])
    auc_retain = _roc_auc(y_r, sc_r)

    return {
        "lira_forget_auc": float(auc_forget),
        "lira_retain_auc": float(auc_retain),
    }
