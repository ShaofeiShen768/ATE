from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torchvision.transforms as T
from torchvision import datasets

from .ag_news import AGNewsDataset, TNewsDataset
from .tiny_imagenet import TinyImageNet


@dataclass(frozen=True)
class DatasetMeta:
    num_classes: int
    input_size: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]


_CIFAR10_META = DatasetMeta(
    num_classes=10,
    input_size=32,
    mean=(0.4914, 0.4822, 0.4465),
    std=(0.2470, 0.2435, 0.2616),
)

_SVHN_META = DatasetMeta(
    num_classes=10,
    input_size=32,
    mean=(0.4377, 0.4438, 0.4728),
    std=(0.1980, 0.2010, 0.1970),
)

_TINY_META = DatasetMeta(
    num_classes=200,
    input_size=64,
    mean=(0.4802, 0.4481, 0.3975),
    std=(0.2302, 0.2265, 0.2262),
)

_AGNEWS_META = DatasetMeta(
    num_classes=4,
    input_size=128,
    mean=(0.0, 0.0, 0.0),
    std=(1.0, 1.0, 1.0),
)

_TNEWS_META = DatasetMeta(
    num_classes=15,
    input_size=128,
    mean=(0.0, 0.0, 0.0),
    std=(1.0, 1.0, 1.0),
)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _is_deit_tiny(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    model_name = model_name.lower().replace("-", "_")
    return model_name in {"deit_tiny", "diet_tiny", "deit_tiny_patch16", "diet_tiny_patch16"}


def build_transforms(name: str, train: bool, meta: DatasetMeta, model_name: Optional[str] = None):
    if train:
        if name in ("cifar10", "svhn"):
            return T.Compose(
                [
                    T.RandomCrop(meta.input_size, padding=4),
                    T.RandomHorizontalFlip(),
                    T.ToTensor(),
                    T.Normalize(meta.mean, meta.std),
                ]
            )
        if name == "tinyimagenet" and _is_deit_tiny(model_name):
            transforms = [
                T.RandomResizedCrop(meta.input_size, scale=(0.8, 1.0), ratio=(0.75, 1.3333333333)),
                T.RandomHorizontalFlip(),
            ]
            if hasattr(T, "RandAugment"):
                transforms.append(T.RandAugment(num_ops=2, magnitude=9))
            transforms.extend(
                [
                    T.ToTensor(),
                    T.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
                    T.RandomErasing(p=0.25, scale=(0.02, 0.2), ratio=(0.3, 3.3), value="random"),
                ]
            )
            return T.Compose(transforms)
        else:
            return T.Compose(
                [
                    T.RandomCrop(meta.input_size, padding=8),
                    T.RandomHorizontalFlip(),
                    T.ToTensor(),
                    T.Normalize(meta.mean, meta.std),
                ]
            )
    else:
        if name == "tinyimagenet" and _is_deit_tiny(model_name):
            return T.Compose([T.ToTensor(), T.Normalize(_IMAGENET_MEAN, _IMAGENET_STD)])
        return T.Compose([T.ToTensor(), T.Normalize(meta.mean, meta.std)])


def build_dataset(name: str, data_dir: str, train: bool, download: bool = True, model_name: Optional[str] = None):
    name = name.lower()
    model_key = (model_name or "").lower().replace("-", "_")
    if name == "cifar10":
        meta = _CIFAR10_META
        tfm = build_transforms(name, train=train, meta=meta, model_name=model_name)
        ds = datasets.CIFAR10(root=data_dir, train=train, download=download, transform=tfm)
        return ds, meta

    if name == "svhn":
        meta = _SVHN_META
        tfm = build_transforms(name, train=train, meta=meta, model_name=model_name)
        split = "train" if train else "test"
        ds = datasets.SVHN(root=data_dir, split=split, download=download, transform=tfm)
        ds.targets = list(ds.labels)  # unify interface
        return ds, meta

    if name == "tinyimagenet":
        meta = _TINY_META
        tfm = build_transforms(name, train=train, meta=meta, model_name=model_name)
        split = "train" if train else "val"
        ds = TinyImageNet(root=data_dir, split=split, transform=tfm)
        return ds, meta

    if name == "agnews":
        if model_key not in {"", "bert_tiny", "bert_tiny_uncased"}:
            raise ValueError("AG News currently supports --model bert_tiny only")
        meta = _AGNEWS_META
        split = "train" if train else "test"
        ds = AGNewsDataset(root=data_dir, split=split, model_name="prajjwal1/bert-tiny", max_length=meta.input_size, download=download)
        return ds, meta

    if name == "tnews":
        if model_key not in {"", "qwen3_0_5b", "qwen3_0_6b", "qwen3_4layer"}:
            raise ValueError("TNEWS currently supports --model qwen3_0_5b/qwen3_0_6b/qwen3_4layer only")
        meta = _TNEWS_META
        split = "train" if train else "validation"
        ds = TNewsDataset(root=data_dir, split=split, model_name="Qwen/Qwen3-0.6B", max_length=meta.input_size, download=download)
        return ds, meta

    raise ValueError(f"Unknown dataset: {name}. Supported: cifar10, svhn, tinyimagenet, agnews, tnews")
