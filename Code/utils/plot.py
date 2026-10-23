# utils/plot.py
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _extract_series(rows: List[Dict[str, Any]], phase: str):
    rs = [r for r in rows if r.get("phase") == phase and "epoch" in r]
    rs.sort(key=lambda x: int(x["epoch"]))
    epochs = [int(r["epoch"]) for r in rs]

    def series(key: str) -> List[Optional[float]]:
        out = []
        for r in rs:
            v = r.get(key, None)
            out.append(float(v) if v is not None else None)
        return out

    return epochs, series


def plot_phase_curves(
    jsonl_path: str,
    out_dir: str,
    phase: str,
    title_prefix: str = "",
) -> None:
    """
    Generate:
      - {phase}_acc.png: val/test/retain/forget accuracy curves
      - {phase}_loss.png: val/test/retain/forget loss curves
    from metrics.jsonl
    """
    rows = read_jsonl(jsonl_path)
    if len(rows) == 0:
        return

    epochs, series = _extract_series(rows, phase)
    if len(epochs) == 0:
        return

    os.makedirs(out_dir, exist_ok=True)

    # --- ACC plot ---
    plt.figure()
    for k, label in [
        ("val_acc", "val_acc"),
        ("test_acc", "test_acc"),
        ("retain_acc", "retain_acc"),
        ("forget_acc", "forget_acc"),
    ]:
        ys = series(k)
        if any(v is not None for v in ys):
            plt.plot(epochs, ys, label=label)
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.title(f"{title_prefix}{phase} accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{phase}_acc.png"), dpi=200)
    plt.close()

    # --- LOSS plot ---
    plt.figure()
    for k, label in [
        ("val_loss", "val_loss"),
        ("test_loss", "test_loss"),
        ("retain_loss", "retain_loss"),
        ("forget_loss", "forget_loss"),
    ]:
        ys = series(k)
        if any(v is not None for v in ys):
            plt.plot(epochs, ys, label=label)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(f"{title_prefix}{phase} loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{phase}_loss.png"), dpi=200)
    plt.close()
