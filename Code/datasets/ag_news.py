from __future__ import annotations

import importlib
import os
import sys
from typing import List, Optional

import torch
from torch.utils.data import Dataset


_HF_DATASETS_MODULES = {}


def _load_hf_columns(name: str, split: str, cache_dir: str, config_name: Optional[str] = None):
    """
    This project has a local top-level package named `datasets`, which shadows the
    Hugging Face package when scripts run from Run/. Temporarily unshadow the full
    datasets.* module tree, load the HF dataset, then restore the local package.
    """
    local_modules = {
        key: value
        for key, value in list(sys.modules.items())
        if key == "datasets" or key.startswith("datasets.")
    }
    run_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    old_path = list(sys.path)
    try:
        for key in local_modules:
            sys.modules.pop(key, None)
        sys.modules.update(_HF_DATASETS_MODULES)
        sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != run_dir]
        hf_datasets = sys.modules.get("datasets")
        if hf_datasets is None:
            hf_datasets = importlib.import_module("datasets")
        _HF_DATASETS_MODULES.clear()
        _HF_DATASETS_MODULES.update(
            {
                key: value
                for key, value in sys.modules.items()
                if key == "datasets" or key.startswith("datasets.")
            }
        )
        if config_name:
            ds = hf_datasets.load_dataset(name, config_name, split=split, cache_dir=cache_dir)
        else:
            ds = hf_datasets.load_dataset(name, split=split, cache_dir=cache_dir)
        return ds
    finally:
        for key in list(sys.modules.keys()):
            if key == "datasets" or key.startswith("datasets."):
                sys.modules.pop(key, None)
        sys.path = old_path
        sys.modules.update(local_modules)


class AGNewsDataset(Dataset):
    """
    AG News text classification dataset backed by Hugging Face datasets.
    Returns (input_ids, label) so existing image-oriented training loops can be reused.
    """

    def __init__(
        self,
        root: str,
        split: str,
        model_name: str = "prajjwal1/bert-tiny",
        max_length: int = 128,
        download: bool = True,
    ) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "AG News with bert_tiny requires `datasets` and `transformers`. "
                "Install them with: pip install datasets transformers"
            ) from exc

        hf_split = "train" if split == "train" else "test"
        try:
            ds = _load_hf_columns("ag_news", split=hf_split, cache_dir=root)
            texts = [str(x) for x in ds["text"]]
            labels = [int(x) for x in ds["label"]]
        except ImportError as exc:
            raise ImportError(
                "AG News requires the Hugging Face `datasets` package. "
                "Install it with: pip install datasets"
            ) from exc
        except Exception as exc:
            if download:
                raise
            raise RuntimeError("AG News is not available in the local Hugging Face cache.") from exc

        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=root, use_fast=True)
        enc = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=int(max_length),
            return_attention_mask=False,
        )

        self.input_ids = torch.tensor(enc["input_ids"], dtype=torch.long)
        self.targets = labels

    def __len__(self) -> int:
        return int(self.input_ids.size(0))

    def __getitem__(self, idx: int):
        return self.input_ids[idx], int(self.targets[idx])


class TNewsDataset(Dataset):
    """
    CLUE/TNEWS Chinese news title classification dataset backed by Hugging Face datasets.
    Returns (input_ids, label) to reuse the existing training and unlearning loops.
    """

    def __init__(
        self,
        root: str,
        split: str,
        model_name: str = "Qwen/Qwen3-0.6B",
        max_length: int = 128,
        download: bool = True,
    ) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "TNEWS with Qwen requires `datasets` and `transformers`. "
                "Install them with: pip install datasets transformers"
            ) from exc

        hf_split = "train" if split == "train" else "validation"
        try:
            ds = _load_hf_columns("clue", split=hf_split, cache_dir=root, config_name="tnews")
            texts = [str(x) for x in ds["sentence"]]
            labels = [int(x) for x in ds["label"]]
        except ImportError as exc:
            raise ImportError(
                "TNEWS requires the Hugging Face `datasets` package. "
                "Install it with: pip install datasets"
            ) from exc
        except Exception as exc:
            if download:
                raise
            raise RuntimeError("CLUE/TNEWS is not available in the local Hugging Face cache.") from exc

        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=root, use_fast=True, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        enc = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=int(max_length),
            return_attention_mask=False,
        )

        self.input_ids = torch.tensor(enc["input_ids"], dtype=torch.long)
        self.targets = labels

    def __len__(self) -> int:
        return int(self.input_ids.size(0))

    def __getitem__(self, idx: int):
        return self.input_ids[idx], int(self.targets[idx])
