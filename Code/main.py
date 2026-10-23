# main.py
from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from datasets import build_dataset
from datasets.builder import build_transforms
from datasets.splits import ForgetRetainSplit, load_split, make_split, save_split
from models import build_model
from train import evaluate, train_one_epoch
from unlearn.lira import fit_lira_global_gaussian, eval_lira_forget_retain_vs_test
from utils.checkpoint import Checkpoint, load_checkpoint, save_checkpoint
from utils.logger import JsonlLogger
from utils.misc import parse_int_list
from utils.plot import plot_phase_curves
from utils.seed import set_seed

from unlearn.ate import IndexedSubset, init_sampling_bounds, ate_unlearning_epoch

# =========================
# NEW: per-phase eval cache
# =========================
# EVAL_CACHE[phase][epoch] = (val_acc, test_acc, retain_acc, forget_acc)
EVAL_CACHE = {}


# -------------------------
# Optim / paths
# -------------------------
def build_optimizer(args, model):
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt_name = args.opt.lower().strip()
    if opt_name == "sgd":
        return torch.optim.SGD(trainable_params, lr=args.lr, momentum=args.momentum, weight_decay=args.wd)
    elif opt_name == "adam":
        return torch.optim.Adam(trainable_params, lr=args.lr, weight_decay=args.wd)
    elif opt_name == "adamw":
        return torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.wd)
    else:
        raise ValueError(f"Unsupported optimizer: {args.opt}. Please use 'sgd', 'adam', or 'adamw'.")


def _ckpt_path(out_dir: str, tag: str) -> str:
    return os.path.join(out_dir, "checkpoints", f"{tag}.pt")


def _split_path(out_dir: str, args) -> str:
    os.makedirs(os.path.join(out_dir, "splits"), exist_ok=True)
    unl_type = getattr(args, "unl_type", "random")
    key = f"{args.dataset}_{unl_type}_{args.forget_mode}_{args.forget_ratio}_{args.forget_classes}_seed{args.split_seed}.json"
    return os.path.join(out_dir, "splits", key)


def _forget_index_path(args) -> str:
    index_dir = args.index_dir or os.path.join(os.path.dirname(__file__), "indices")
    os.makedirs(index_dir, exist_ok=True)
    if getattr(args, "forget_mode", "random") == "class" or getattr(args, "unl_type", "random") == "class":
        classes = str(getattr(args, "forget_classes", "")).replace(",", "-")
        return os.path.abspath(
            os.path.join(
                index_dir,
                f"{args.dataset}{args.seed}{args.unl_type}{args.forget_ratio}class{classes}.npy",
            )
        )
    return os.path.abspath(os.path.join(index_dir, f"{args.dataset}{args.seed}{args.unl_type}{args.forget_ratio}.npy"))


def _scenario_suffix(args) -> str:
    suffix = str(args.forget_ratio) + args.unl_type
    if getattr(args, "forget_mode", "random") == "class" or getattr(args, "unl_type", "random") == "class":
        classes = str(getattr(args, "forget_classes", "")).replace(",", "-")
        suffix += "class" + classes
    return suffix


# -------------------------
# Split retain -> (train,val)
# -------------------------
def split_retain_train_val(
    retain_indices: Sequence[int],
    val_ratio: float,
    seed: int,
) -> Tuple[list[int], list[int]]:
    retain_indices = list(retain_indices)
    n = len(retain_indices)
    if n <= 1 or val_ratio <= 0:
        return sorted(retain_indices), []

    rng = np.random.default_rng(seed)
    k = int(round(n * float(val_ratio)))
    k = max(1, min(k, n - 1))
    val_idx = rng.choice(np.array(retain_indices), size=k, replace=False).tolist()
    val_set = set(val_idx)
    train_idx = [i for i in retain_indices if i not in val_set]
    return sorted(train_idx), sorted(val_idx)


def _subset_with_targets(dataset, indices: Sequence[int]):
    subset = Subset(dataset, list(indices))
    targets = getattr(dataset, "targets", None)
    if targets is not None:
        subset.targets = [int(targets[i]) for i in indices]
    return subset


def _tinyimagenet_split_path(args) -> str:
    os.makedirs(os.path.join(args.out_dir, "splits"), exist_ok=True)
    return os.path.join(args.out_dir, "splits", f"{args.dataset}_train80_val10_test10_seed{args.split_seed}.npz")


def build_tinyimagenet_train_val_test(args):
    full_train_aug, meta = build_dataset(
        args.dataset, args.data_dir, train=True, download=True, model_name=args.model
    )
    full_train_eval, _ = build_dataset(
        args.dataset, args.data_dir, train=True, download=True, model_name=""
    )
    n = len(full_train_aug)
    split_path = _tinyimagenet_split_path(args)

    if os.path.exists(split_path):
        payload = np.load(split_path)
        train_indices = payload["train_indices"].astype(np.int64).tolist()
        val_indices = payload["val_indices"].astype(np.int64).tolist()
        test_indices = payload["test_indices"].astype(np.int64).tolist()
    else:
        rng = np.random.default_rng(args.split_seed)
        perm = rng.permutation(n)
        test_n = int(round(n * 0.10))
        val_n = int(round(n * 0.10))
        test_indices = sorted(perm[:test_n].astype(np.int64).tolist())
        val_indices = sorted(perm[test_n:test_n + val_n].astype(np.int64).tolist())
        train_indices = sorted(perm[test_n + val_n:].astype(np.int64).tolist())
        np.savez(
            split_path,
            train_indices=np.asarray(train_indices, dtype=np.int64),
            val_indices=np.asarray(val_indices, dtype=np.int64),
            test_indices=np.asarray(test_indices, dtype=np.int64),
        )
        print(f"[data split] saved TinyImageNet train/val/test split to: {split_path}")

    train_ds = _subset_with_targets(full_train_aug, train_indices)
    val_ds = _subset_with_targets(full_train_eval, val_indices)
    test_ds = _subset_with_targets(full_train_eval, test_indices)
    print(
        "[data split] TinyImageNet uses train-folder labels only: "
        f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}"
    )
    return train_ds, val_ds, test_ds, meta


def get_loaders(args, train_ds, test_ds, split, val_ds=None):
    if val_ds is None:
        retain_train_idx, retain_val_idx = split_retain_train_val(split.retain_indices, args.val_ratio, args.val_seed)
        retain_val_ds = Subset(train_ds, retain_val_idx) if len(retain_val_idx) > 0 else None
    else:
        retain_train_idx = sorted(split.retain_indices)
        retain_val_ds = val_ds
    train_worker_kwargs = {"persistent_workers": True} if args.num_workers > 0 else {}

    retain_train_ds = Subset(train_ds, retain_train_idx)
    forget_ds = Subset(train_ds, split.forget_indices)

    retain_train_loader = DataLoader(
        retain_train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, **train_worker_kwargs
    )
    forget_loader = DataLoader(
        forget_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, **train_worker_kwargs
    )

    retain_train_eval = DataLoader(
        retain_train_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )
    forget_eval = DataLoader(
        forget_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    val_loader = None
    if retain_val_ds is not None:
        val_loader = DataLoader(
            retain_val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True
        )

    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    return retain_train_loader, forget_loader, retain_train_eval, forget_eval, val_loader, test_loader


# -------------------------
# Logging + per-epoch eval
# -------------------------
def eval_and_log(
    phase: str,
    epoch: int,
    model,
    device,
    retain_eval,
    forget_eval,
    val_loader,
    test_loader,
    logger: JsonlLogger,
):
    m_retain = evaluate(model, retain_eval, device=device)
    m_forget = evaluate(model, forget_eval, device=device)
    m_test = evaluate(model, test_loader, device=device)

    if val_loader is not None:
        m_val = evaluate(model, val_loader, device=device)
        val_acc, val_loss = float(m_val.acc), float(m_val.loss)
        val_str = f"{val_acc:.4f}"
    else:
        val_acc, val_loss = float("nan"), float("nan")
        val_str = "NA"

    record = {
        "phase": phase,
        "epoch": int(epoch),
        "retain_acc": float(m_retain.acc),
        "forget_acc": float(m_forget.acc),
        "test_acc": float(m_test.acc),
        "val_acc": None if np.isnan(val_acc) else val_acc,
        "retain_loss": float(m_retain.loss),
        "forget_loss": float(m_forget.loss),
        "test_loss": float(m_test.loss),
        "val_loss": None if np.isnan(val_loss) else val_loss,
    }

    logger.log(record)
    print(
        f"[{phase} ep{epoch}] "
        f"val={val_str} test={m_test.acc:.4f} retain={m_retain.acc:.4f} forget={m_forget.acc:.4f}"
    )

    # --------- NEW: cache accuracies for numpy export ---------
    phase_map = EVAL_CACHE.setdefault(str(phase), {})
    phase_map[int(epoch)] = (
        float(val_acc),          # val
        float(m_test.acc),       # test
        float(m_retain.acc),     # retain
        float(m_forget.acc),     # forget
    )
    return record


def save_eval_curve_npy(phase: str, filename: Optional[str] = None) -> str:
    """
    Save a numpy array of shape (4, T) to current working directory:
      dim0 order: [val, test, retain, forget]
      dim1: epochs in order

    If the phase has epoch=0 cached, we will allocate T=max_epoch+1 and use index=epoch.
    Otherwise, we allocate T=max_epoch and use index=epoch-1 (i.e., epochs start from 1).
    """
    mp = EVAL_CACHE.get(phase, {})
    if not mp:
        print(f"[eval] no cached evals for phase={phase}, skip saving npy")
        return ""

    max_ep = max(mp.keys())
    has_ep0 = 0 in mp

    T = max_ep + 1 if has_ep0 else max_ep
    arr = np.full((4, T), np.nan, dtype=np.float32)  # (val, test, retain, forget) x epochs

    for ep, (v, t, r, f) in mp.items():
        idx = ep if has_ep0 else (ep - 1)
        if 0 <= idx < T:
            arr[:, idx] = np.array([v, t, r, f], dtype=np.float32)

    out = filename or f"{phase}.npy"
    np.save(out, arr)
    print(f"[eval] saved {out}, shape={arr.shape}, order=[val,test,retain,forget]")
    return out


def _scenario_retrain_ckpt_path(args) -> str:
    return os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "Retrain_Model",
            "retrain" + args.dataset + str(args.seed) + args.model + _scenario_suffix(args) + ".pt",
        )
    )


def _scenario_original_ckpt_path(args) -> str:
    if args.dataset not in {"tinyimagenet", "agnews", "tnews"}:
        return _ckpt_path(args.out_dir, "original")
    tag = "original" + args.dataset + args.model + args.unl_type
    return os.path.abspath(_ckpt_path(args.out_dir, tag))


def _default_original_ckpt_path(args) -> str:
    if args.orig_ckpt:
        return args.orig_ckpt
    if args.dataset not in {"tinyimagenet", "agnews", "tnews"}:
        return _ckpt_path(args.out_dir, "original")
    scenario_path = _scenario_original_ckpt_path(args)
    if os.path.exists(scenario_path):
        return scenario_path
    return _ckpt_path(args.out_dir, "original")


@torch.no_grad()
def _prediction_confidences(model, loader, device) -> np.ndarray:
    model.eval()
    confs = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        probs = F.softmax(model(x), dim=1)
        confs.append(probs.max(dim=1).values.detach().cpu().numpy())
    if not confs:
        return np.asarray([], dtype=np.float32)
    return np.concatenate(confs).astype(np.float32, copy=False)


def _load_split_from_forget_indices(dataset_size: int, forget_indices: Sequence[int]) -> ForgetRetainSplit:
    forget = sorted(int(i) for i in forget_indices)
    if len(forget) == 0 or len(forget) >= dataset_size:
        raise ValueError("Forget index file produced an empty forget set or empty retain set.")
    forget_set = set(forget)
    if min(forget) < 0 or max(forget) >= dataset_size or len(forget_set) != len(forget):
        raise ValueError("Forget index file contains invalid or duplicate indices.")
    retain = [i for i in range(dataset_size) if i not in forget_set]
    return ForgetRetainSplit(forget_indices=forget, retain_indices=retain)


def make_highmem_split(args, train_ds, meta, device, for_small_images: bool) -> ForgetRetainSplit:
    n = len(train_ds)
    forget_n = int(round(n * float(args.forget_ratio)))
    forget_n = max(1, min(forget_n, n - 1))
    candidate_n = max(forget_n + 1, min(n - 1, forget_n * 2))

    rng = np.random.default_rng(args.split_seed)
    candidate_indices = np.asarray(rng.choice(n, size=candidate_n, replace=False), dtype=np.int64)

    original_ckpt_path = _default_original_ckpt_path(args)
    if not os.path.exists(original_ckpt_path):
        raise FileNotFoundError(
            f"highmem requires an original full-data checkpoint: {original_ckpt_path}. "
            "Run --phase train_original first or pass --orig_ckpt."
        )

    original_model = build_model(args.model, num_classes=meta.num_classes, for_small_images=for_small_images).to(device)
    original_ckpt = load_checkpoint(original_ckpt_path, map_location="cpu")
    original_model.load_state_dict(original_ckpt.model_state, strict=True)
    original_model.eval()
    for p in original_model.parameters():
        p.requires_grad_(False)

    candidate_set = set(candidate_indices.tolist())
    probe_train_indices = [i for i in range(n) if i not in candidate_set]

    highmem_model = build_model(args.model, num_classes=meta.num_classes, for_small_images=for_small_images).to(device)
    highmem_args = argparse.Namespace(**vars(args))
    optimizer = build_optimizer(highmem_args, highmem_model)
    probe_train_loader = DataLoader(
        Subset(train_ds, probe_train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print(
        f"[split highmem] sampled {candidate_n} candidates, "
        f"training probe retrain model on {len(probe_train_indices)} retained samples for {args.epochs} epochs "
        f"with lr={args.lr}, wd={args.wd}, opt={args.opt}"
    )
    for ep in range(1, args.epochs + 1):
        stats = train_one_epoch(highmem_model, probe_train_loader, optimizer, device=device)
        print(f"[split highmem ep{ep}] loss={stats.loss:.4f} acc={stats.acc:.4f}")

    conf_train_ds, _ = build_dataset(args.dataset, args.data_dir, train=True, download=True, model_name=args.model)
    if hasattr(conf_train_ds, "transform"):
        conf_train_ds.transform = build_transforms(args.dataset, train=False, meta=meta, model_name=args.model)
    confidence_loader = DataLoader(
        Subset(conf_train_ds, candidate_indices.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    original_conf = _prediction_confidences(original_model, confidence_loader, device)
    highmem_conf = _prediction_confidences(highmem_model, confidence_loader, device)
    diff = np.abs(highmem_conf - original_conf)
    selected_positions = np.argsort(-diff, kind="stable")[:forget_n]
    forget_indices = sorted(candidate_indices[selected_positions].astype(np.int64).tolist())
    print(
        f"[split highmem] selected {len(forget_indices)} forget samples "
        f"from top confidence differences"
    )
    return _load_split_from_forget_indices(n, forget_indices)

# -------------------------
# LiRA cache (fit once, reuse)
# -------------------------
def lira_cache_path(args) -> str:
    """
    Cache key includes dataset/model + LiRA fitting hyperparams.
    If you run different LiRA hyperparams under same out_dir, it won't collide.
    """
    os.makedirs(os.path.join(args.out_dir, "lira"), exist_ok=True)
    key = (
        f"{args.dataset}_{args.model}_"
        f"S{args.lira_shadows}_E{args.lira_shadow_epochs}_R{args.lira_shadow_subset_ratio}_"
        f"F{args.lira_fit_max}_LR{args.lira_shadow_lr}_WD{args.lira_shadow_wd}_seed{args.seed}"
    )
    return os.path.join(args.out_dir, "lira", f"lira_cache_{key}.pt")


def run_lira_if_enabled(
    args,
    *,
    model,
    device,
    train_ds,
    test_ds,
    split,
    meta,
    for_small_images: bool,
) -> Optional[dict]:
    if not args.lira:
        return None

    cache_path = lira_cache_path(args)

    g, fit_sec = fit_lira_global_gaussian(
        train_ds=train_ds,
        build_shadow_model=lambda: build_model(
            args.model, num_classes=meta.num_classes, for_small_images=for_small_images
        ),
        device=device,
        out_cache_path=cache_path,
        shadows=args.lira_shadows,
        shadow_epochs=args.lira_shadow_epochs,
        shadow_subset_ratio=args.lira_shadow_subset_ratio,
        fit_max=args.lira_fit_max,
        batch_size=min(args.batch_size, 256),
        num_workers=max(1, args.num_workers // 2),
        lr=args.lira_shadow_lr,
        wd=args.lira_shadow_wd,
        seed=args.seed,
        force_recompute=args.lira_force_recompute,
    )

    lira_metrics = eval_lira_forget_retain_vs_test(
        model=model,
        device=device,
        g=g,
        train_ds=train_ds,
        test_ds=test_ds,
        forget_indices=split.forget_indices,
        retain_indices=split.retain_indices,
        eval_max=args.lira_eval_max,
        batch_size=max(256, args.batch_size),
        num_workers=max(1, args.num_workers // 2),
        seed=args.seed,
    )
    lira_metrics["lira_fit_sec"] = float(fit_sec)
    lira_metrics["lira_cache_path"] = cache_path
    return lira_metrics


# -------------------------
# Final report print + log
# -------------------------
@torch.no_grad()
def evaluate_test_class_groups(model, loader, device, forget_classes: Sequence[int]) -> dict:
    model.eval()
    forget_set = {int(c) for c in forget_classes}
    forget_correct = 0
    forget_total = 0
    retain_correct = 0
    retain_total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = torch.as_tensor(y, device=device)
        pred = model(x).argmax(dim=1)

        forget_mask = torch.zeros_like(y, dtype=torch.bool)
        for c in forget_set:
            forget_mask |= (y == c)
        retain_mask = ~forget_mask

        if forget_mask.any():
            forget_correct += int((pred[forget_mask] == y[forget_mask]).sum().item())
            forget_total += int(forget_mask.sum().item())
        if retain_mask.any():
            retain_correct += int((pred[retain_mask] == y[retain_mask]).sum().item())
            retain_total += int(retain_mask.sum().item())

    return {
        "test_forget_class_acc": (forget_correct / forget_total) if forget_total else None,
        "test_retain_class_acc": (retain_correct / retain_total) if retain_total else None,
        "test_forget_class_count": forget_total,
        "test_retain_class_count": retain_total,
    }


def final_report(
    *,
    phase: str,
    final_epoch: int,
    model,
    device,
    retain_eval,
    forget_eval,
    val_loader,
    test_loader,
    logger: JsonlLogger,
    algo_sec: float,
    total_sec: float,
    lira_metrics: Optional[dict],
    test_forget_classes: Optional[Sequence[int]] = None,
):
    m_retain = evaluate(model, retain_eval, device=device)
    m_forget = evaluate(model, forget_eval, device=device)
    m_test = evaluate(model, test_loader, device=device)

    if val_loader is not None:
        m_val = evaluate(model, val_loader, device=device)
        val_acc, val_loss = m_val.acc, m_val.loss
    else:
        val_acc, val_loss = None, None

    record = {
        "phase": phase,
        "epoch": int(final_epoch),
        "final": True,
        "val_acc": val_acc,
        "test_acc": m_test.acc,
        "retain_acc": m_retain.acc,
        "forget_acc": m_forget.acc,
        "val_loss": val_loss,
        "test_loss": m_test.loss,
        "retain_loss": m_retain.loss,
        "forget_loss": m_forget.loss,
        "algo_sec": float(algo_sec),
        "total_sec": float(total_sec),
    }
    if lira_metrics is not None:
        record.update(lira_metrics)
    class_test_metrics = None
    if test_forget_classes:
        class_test_metrics = evaluate_test_class_groups(model, test_loader, device, test_forget_classes)
        record.update(class_test_metrics)

    logger.log(record)

    print("\n" + "=" * 78)
    print(f"FINAL REPORT [{phase}]")
    print(f"  val_acc        : {val_acc if val_acc is not None else 'NA'}")
    print(f"  test_acc       : {m_test.acc:.4f}")
    if class_test_metrics is not None:
        retain_class_acc = class_test_metrics["test_retain_class_acc"]
        forget_class_acc = class_test_metrics["test_forget_class_acc"]
        retain_class_str = "NA" if retain_class_acc is None else f"{retain_class_acc:.4f}"
        forget_class_str = "NA" if forget_class_acc is None else f"{forget_class_acc:.4f}"
        print(f"  test_retain_class_acc : {retain_class_str}")
        print(f"  test_forget_class_acc : {forget_class_str}")
    print(f"  retain_acc     : {m_retain.acc:.4f}")
    print(f"  forget_acc     : {m_forget.acc:.4f}")
    print(f"  algo_time_sec  : {algo_sec:.2f}   (updates + unlearning ops; excludes eval & LiRA)")
    print(f"  total_time_sec : {total_sec:.2f}  (includes eval + optional LiRA)")
    if lira_metrics is not None:
        print(f"  LiRA forget_auc: {lira_metrics.get('lira_forget_auc', float('nan')):.4f}")
        print(f"  LiRA retain_auc: {lira_metrics.get('lira_retain_auc', float('nan')):.4f}")
        print(f"  LiRA fit_sec   : {lira_metrics.get('lira_fit_sec', float('nan')):.2f}")
        print(f"  LiRA cache     : {lira_metrics.get('lira_cache_path', '')}")
    else:
        print("  LiRA           : disabled")
    print("=" * 78 + "\n")


def main():
    parser = argparse.ArgumentParser("Machine Unlearning Framework (CIFAR10/SVHN/TinyImageNet/AGNews/TNEWS + ResNet/DeiT-Tiny/BERT-Tiny/Qwen3)")

    parser.add_argument(
        "--phase", type=str, required=True,
        choices=["train_original", "retrain", "ate"]
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "svhn", "tinyimagenet", "agnews", "tnews"])
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet18",
        choices=[
            "resnet18",
            "resnet50",
            "deit_tiny",
            "diet_tiny",
            "deit_tiny_patch16",
            "diet_tiny_patch16",
            "bert_tiny",
            "bert_tiny_uncased",
            "qwen3_0_5b",
            "qwen3_0_6b",
            "qwen3_4layer",
        ],
    )
    parser.add_argument("--out_dir", type=str, default="./runs/exp0")
    parser.add_argument("--unl_type", type=str, default="random", choices=["random", "highmem", "class"])
    parser.add_argument(
        "--index_dir",
        type=str,
        default="",
        help="directory for reusable forget-index npy files; default is Run/indices",
    )

    # Split / forgetting setup
    parser.add_argument("--forget_mode", type=str, default="random", choices=["random", "class"])
    parser.add_argument("--forget_ratio", type=float, default=0.1)
    parser.add_argument("--forget_classes", type=str, default="", help="comma-separated class ids, used when forget_mode=class")
    parser.add_argument("--split_seed", type=int, default=0)

    # Validation split from retain set
    parser.add_argument("--val_ratio", type=float, default=0.1, help="split a validation subset from retain data")
    parser.add_argument("--val_seed", type=int, default=0)

    # Training HPs
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--opt", type=str, default="sgd", choices=["sgd", "adamw", "adam"])
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)

    # Checkpoint
    parser.add_argument(
        "--orig_ckpt",
        type=str,
        default="",
        help="path to original model checkpoint; TinyImageNet defaults to original{dataset}{model}{unl_type}.pt, others use original.pt",
    )
    # LiRA (optional; shadow-based global Gaussian; cached & reused)
    parser.add_argument("--lira", action="store_true", help="run LiRA-style evaluation (cached shadows->Gaussian)")
    parser.add_argument("--lira_shadows", type=int, default=8)
    parser.add_argument("--lira_shadow_epochs", type=int, default=20)
    parser.add_argument("--lira_shadow_subset_ratio", type=float, default=0.5)
    parser.add_argument("--lira_fit_max", type=int, default=10000)
    parser.add_argument("--lira_eval_max", type=int, default=3000)
    parser.add_argument("--lira_shadow_lr", type=float, default=0.001)
    parser.add_argument("--lira_shadow_wd", type=float, default=5e-4)
    parser.add_argument("--lira_force_recompute", action="store_true")


    # ATE
    parser.add_argument("--ate_epochs", type=int, default=5, help="number of ATE unlearning epochs")
    parser.add_argument("--ate_lr", type=float, default=1e-4, help="learning rate for ATE unlearning")
    parser.add_argument("--ate_sample_size", type=int, default=16, help="number of confidence targets sampled per forget sample")
    parser.add_argument("--ate_clip_eps", type=float, default=0.2, help="ATE policy-ratio clip epsilon")
    parser.add_argument("--ate_policy_default", type=float, default=1e-8, help="default value for non-label entries in ATE policy targets")
    parser.add_argument("--ate_forget_weight", type=float, default=2.0, help="weight for forget distillation loss in the joint ATE update")
    parser.add_argument("--ate_retain_weight", type=float, default=1.0, help="weight for retain CE loss in the joint ATE update")

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    logger = JsonlLogger(os.path.join(args.out_dir, "metrics.jsonl"))

    set_seed(args.seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_ds = None
    if args.dataset == "tinyimagenet":
        train_ds, val_ds, test_ds, meta = build_tinyimagenet_train_val_test(args)
    else:
        train_ds, meta = build_dataset(args.dataset, args.data_dir, train=True, download=True, model_name=args.model)
        test_ds, _ = build_dataset(args.dataset, args.data_dir, train=False, download=True, model_name=args.model)
    for_small = args.dataset in ("cifar10", "svhn")

    forget_classes = parse_int_list(args.forget_classes)

    split_file = _split_path(out_dir=args.out_dir, args=argparse.Namespace(
        dataset=args.dataset,
        unl_type=args.unl_type,
        forget_mode=args.forget_mode,
        forget_ratio=args.forget_ratio,
        forget_classes=args.forget_classes,
        split_seed=args.split_seed,
    ))
    index_file = _forget_index_path(args)
    if os.path.exists(split_file):
        split = load_split(split_file)
        if (
            len(split.forget_indices) == 0
            or len(split.retain_indices) == 0
            or max(split.forget_indices + split.retain_indices) >= len(train_ds)
            or len(split.forget_indices) + len(split.retain_indices) != len(train_ds)
        ):
            print(f"[split] ignoring stale split with incompatible dataset size: {split_file}")
            os.remove(split_file)
            if os.path.exists(index_file):
                os.remove(index_file)
            split = None
        else:
            if not os.path.exists(index_file):
                np.save(index_file, np.asarray(split.forget_indices, dtype=np.int64))
    else:
        split = None

    if split is None:
        if os.path.exists(index_file):
            try:
                split = _load_split_from_forget_indices(len(train_ds), np.load(index_file))
                print(f"[split] loaded forget indices from: {index_file}")
            except ValueError:
                print(f"[split] ignoring stale forget-index file with incompatible dataset size: {index_file}")
                os.remove(index_file)
        if args.unl_type == "class" and args.forget_mode != "class":
            raise ValueError("unl_type=class requires --forget_mode class")
        if split is None and args.unl_type in {"random", "class"}:
            split = make_split(train_ds, args.forget_mode, args.forget_ratio, forget_classes, seed=args.split_seed)
            np.save(index_file, np.asarray(split.forget_indices, dtype=np.int64))
            print(f"[split {args.unl_type}] saved forget indices to: {index_file}")
        elif split is None and args.unl_type == "highmem":
            if args.forget_mode != "random":
                raise ValueError("unl_type=highmem currently requires --forget_mode random")
            split = make_highmem_split(args, train_ds, meta, device, for_small)
            np.save(index_file, np.asarray(split.forget_indices, dtype=np.int64))
            print(f"[split highmem] saved forget indices to: {index_file}")
        elif split is None:
            raise ValueError(f"Unsupported unl_type: {args.unl_type}")
        save_split(
            split_file,
            split,
            meta={
                "dataset": args.dataset,
                "unl_type": args.unl_type,
                "index_file": index_file,
                "forget_mode": args.forget_mode,
                "forget_ratio": args.forget_ratio,
                "forget_classes": forget_classes,
                "split_seed": args.split_seed,
            },
        )

    retain_train_loader, forget_loader, retain_eval, forget_eval, val_loader, test_loader = get_loaders(
        args, train_ds, test_ds, split, val_ds=val_ds
    )
    # ------------------------ train_original ------------------------
    if args.phase == "train_original":
        total_t0 = time.perf_counter()

        model = build_model(args.model, num_classes=meta.num_classes, for_small_images=for_small).to(device)
        optimizer = build_optimizer(args, model)

        algo_sec = 0.0
        best = -1.0
        original_ckpt_path = _scenario_original_ckpt_path(args)
        full_train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True
        )

        for ep in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            train_one_epoch(model, full_train_loader, optimizer, device=device)
            algo_sec += (time.perf_counter() - t0)

            rec = eval_and_log("train_original", ep, model, device, retain_eval, forget_eval, val_loader, test_loader, logger)

            if rec["test_acc"] > best:
                best = rec["test_acc"]
                save_checkpoint(
                    original_ckpt_path,
                    Checkpoint(
                        model_state=model.state_dict(),
                        optim_state=optimizer.state_dict(),
                        epoch=ep,
                        best_metric=best,
                        meta={"args": vars(args), "dataset_meta": asdict(meta)},
                    ),
                )
                print(f"[train_original] saved best original model to {original_ckpt_path}")

        lira_metrics = run_lira_if_enabled(
            args,
            model=model,
            device=device,
            train_ds=train_ds,
            test_ds=test_ds,
            split=split,
            meta=meta,
            for_small_images=for_small,
        )

        total_sec = time.perf_counter() - total_t0
        final_report(
            phase="train_original",
            final_epoch=args.epochs,
            model=model,
            device=device,
            retain_eval=retain_eval,
            forget_eval=forget_eval,
            val_loader=val_loader,
            test_loader=test_loader,
            logger=logger,
            algo_sec=algo_sec,
            total_sec=total_sec,
            lira_metrics=lira_metrics,
            test_forget_classes=forget_classes if args.forget_mode == "class" else None,
        )

        plot_phase_curves(os.path.join(args.out_dir, "metrics.jsonl"), os.path.join(args.out_dir, "plots"), "train_original")
        save_eval_curve_npy("train_original")  # NEW
        return

    # ------------------------ load original ------------------------
    orig_ckpt = _default_original_ckpt_path(args)
    ckpt = load_checkpoint(orig_ckpt, map_location="cpu")
    print(f"[load_original] loaded original model from: {orig_ckpt}")

    base_model = build_model(args.model, num_classes=meta.num_classes, for_small_images=for_small)
    base_model.load_state_dict(ckpt.model_state, strict=True)
    base_model = base_model.to(device)

    # ------------------------ retrain ------------------------
    if args.phase == "retrain":
        total_t0 = time.perf_counter()

        model = build_model(args.model, num_classes=meta.num_classes, for_small_images=for_small).to(device)
        optimizer = build_optimizer(args, model)

        algo_sec = 0.0
        for ep in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            train_one_epoch(model, retain_train_loader, optimizer, device=device)
            algo_sec += (time.perf_counter() - t0)

            eval_and_log("retrain", ep, model, device, retain_eval, forget_eval, val_loader, test_loader, logger)

        save_checkpoint(
            _ckpt_path(args.out_dir, "retrain"),
            Checkpoint(model_state=model.state_dict(), epoch=args.epochs, meta={"args": vars(args)}),
        )
        retrain_export_path = _scenario_retrain_ckpt_path(args)
        save_checkpoint(
            retrain_export_path,
            Checkpoint(model_state=model.state_dict(), epoch=args.epochs, meta={"args": vars(args)}),
        )
        print(f"[retrain] saved model to {retrain_export_path}")

        lira_metrics = run_lira_if_enabled(
            args,
            model=model,
            device=device,
            train_ds=train_ds,
            test_ds=test_ds,
            split=split,
            meta=meta,
            for_small_images=for_small,
        )

        total_sec = time.perf_counter() - total_t0
        final_report(
            phase="retrain",
            final_epoch=args.epochs,
            model=model,
            device=device,
            retain_eval=retain_eval,
            forget_eval=forget_eval,
            val_loader=val_loader,
            test_loader=test_loader,
            logger=logger,
            algo_sec=algo_sec,
            total_sec=total_sec,
            lira_metrics=lira_metrics,
            test_forget_classes=forget_classes if args.forget_mode == "class" else None,
        )
        plot_phase_curves(os.path.join(args.out_dir, "metrics.jsonl"), os.path.join(args.out_dir, "plots"), "retrain")
        save_eval_curve_npy("retrain")  # NEW
        return

    # ------------------------ ate ------------------------
    if args.phase == "ate":
        total_t0 = time.perf_counter()

        # current trainable model
        model = base_model

        # frozen original model for p_orig(y|x)
        orig_model = build_model(args.model, num_classes=meta.num_classes, for_small_images=for_small).to(device)
        orig_model.load_state_dict(ckpt.model_state, strict=True)
        orig_model.eval()
        for p in orig_model.parameters():
            p.requires_grad_(False)

        # build forget loader with local indices for [l_x, u_x] tracking
        forget_indexed_ds = IndexedSubset(train_ds, split.forget_indices)
        ate_worker_kwargs = {"persistent_workers": True} if args.num_workers > 0 else {}

        forget_loader_ate = DataLoader(
            forget_indexed_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            **ate_worker_kwargs,
        )

        forget_loader_init = DataLoader(
            forget_indexed_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        # initialize sampling bounds [0, p_orig(y|x)] and cache original probabilities once
        lower_bounds, upper_bounds, orig_probs_cache = init_sampling_bounds(
            orig_model, forget_loader_init, device=device, return_orig_probs=True
        )
        if device.type == "cuda":
            lower_bounds = lower_bounds.to(device, non_blocking=True)
            upper_bounds = upper_bounds.to(device, non_blocking=True)
            orig_probs_cache = orig_probs_cache.to(device, non_blocking=True)

        ate_args = argparse.Namespace(**vars(args))
        ate_args.lr = args.ate_lr
        optimizer = build_optimizer(ate_args, model)

        algo_sec = 0.0
        for ep in range(1, args.ate_epochs + 1):
            t0 = time.perf_counter()
            stats = ate_unlearning_epoch(
                model=model,
                orig_model=orig_model,
                forget_loader=forget_loader_ate,
                retain_loader=retain_train_loader,
                optimizer=optimizer,
                device=device,
                lower_bounds=lower_bounds,
                upper_bounds=upper_bounds,
                sample_size=args.ate_sample_size,
                clip_eps=args.ate_clip_eps,
                forget_weight=args.ate_forget_weight,
                retain_weight=args.ate_retain_weight,
                policy_default=args.ate_policy_default,
                orig_probs_cache=orig_probs_cache,
            )
            algo_sec += (time.perf_counter() - t0)

            print(
                f"[ate-train ep{ep}] total_loss={stats.loss:.4f} "
                f"distill_loss={stats.distill_loss:.4f} "
                f"policy_loss={stats.policy_loss:.4f} "
                f"retain_loss={stats.retain_loss:.4f} "
                f"reward_mean={stats.reward_mean:.4f} "
                f"bound_width={stats.bound_width_mean:.4f}"
            )

            eval_and_log("ate", ep, model, device, retain_eval, forget_eval, val_loader, test_loader, logger)

        save_checkpoint(
            _ckpt_path(args.out_dir, "ate"),
            Checkpoint(
                model_state=model.state_dict(),
                epoch=args.ate_epochs,
                meta={"args": vars(args)},
            ),
        )

        lira_metrics = run_lira_if_enabled(
            args,
            model=model,
            device=device,
            train_ds=train_ds,
            test_ds=test_ds,
            split=split,
            meta=meta,
            for_small_images=for_small,
        )

        total_sec = time.perf_counter() - total_t0
        final_report(
            phase="ate",
            final_epoch=args.ate_epochs,
            model=model,
            device=device,
            retain_eval=retain_eval,
            forget_eval=forget_eval,
            val_loader=val_loader,
            test_loader=test_loader,
            logger=logger,
            algo_sec=algo_sec,
            total_sec=total_sec,
            lira_metrics=lira_metrics,
            test_forget_classes=forget_classes if args.forget_mode == "class" else None,
        )
        plot_phase_curves(os.path.join(args.out_dir, "metrics.jsonl"), os.path.join(args.out_dir, "plots"), "ate")
        save_eval_curve_npy("ate")
        return





if __name__ == "__main__":
    main()
