from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class TrainStats:
    loss: float
    acc: float
    
    
def set_requires_grad_from_grad_mask(model: nn.Module, grad_mask: Dict[str, torch.Tensor]) -> None:
    """
    If a parameter tensor's grad_mask is all zeros -> freeze it (requires_grad=False).
    Otherwise keep it trainable (requires_grad=True).
    NOTE: if grad_mask is element-wise with some 1s, we cannot partially freeze the tensor.
    """
    for name, p in model.named_parameters():
        m = grad_mask.get(name, None)
        if m is None:
            p.requires_grad_(True)
            continue
        # mask stored on CPU usually
        if float(m.max().item()) == 0.0:
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)


@torch.no_grad()
def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()


def _apply_grad_mask(model: nn.Module, grad_mask: Dict[str, torch.Tensor]) -> None:
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if name in grad_mask:
            m = grad_mask[name]
            if m.device != p.grad.device:
                m = m.to(p.grad.device)
            p.grad.mul_(m)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    grad_mask: Optional[Dict[str, torch.Tensor]] = None,
) -> TrainStats:
    model.train()
    ce = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_acc = 0.0
    n = 0

    pbar = tqdm(loader, desc="train", leave=False)
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = torch.as_tensor(y, device=device)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with autocast():
                logits = model(x)
                loss = ce(logits, y)
            scaler.scale(loss).backward()
            if grad_mask is not None:
                _apply_grad_mask(model, grad_mask)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = ce(logits, y)
            loss.backward()
            if grad_mask is not None:
                _apply_grad_mask(model, grad_mask)
            optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy(logits.detach(), y.detach()) * bs
        n += bs
        pbar.set_postfix(loss=total_loss / max(1, n), acc=total_acc / max(1, n))

    return TrainStats(loss=total_loss / max(1, n), acc=total_acc / max(1, n))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> TrainStats:
    model.eval()
    ce = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_acc = 0.0
    n = 0

    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(device, non_blocking=True)
        y = torch.as_tensor(y, device=device)

        logits = model(x)
        loss = ce(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy(logits, y) * bs
        n += bs

    return TrainStats(loss=total_loss / max(1, n), acc=total_acc / max(1, n))
