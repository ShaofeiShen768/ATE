from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from PIL import Image
from torch.utils.data import Dataset


class TinyImageNet(Dataset):
    """
    Tiny-ImageNet-200 loader.

    Expected directory structure:
      tiny-imagenet-200/
        train/<wnid>/images/*.JPEG
        val/images/*.JPEG
        val/val_annotations.txt
        wnids.txt
    """

    def __init__(self, root: str, split: str = "train", transform=None) -> None:
        assert split in ("train", "val"), "split must be 'train' or 'val'"
        self.root = Path(root)
        self.split = split
        self.transform = transform

        wnids_path = self.root / "wnids.txt"
        if not wnids_path.exists():
            raise FileNotFoundError(
                f"Cannot find wnids.txt under {self.root}. "
                "Please set --data_dir to the extracted tiny-imagenet-200 folder."
            )
        self.wnids = [l.strip() for l in wnids_path.read_text().splitlines() if l.strip()]
        self.class_to_idx = {wnid: i for i, wnid in enumerate(self.wnids)}

        self.samples: List[Tuple[str, int]] = []
        if split == "train":
            self._build_train()
        else:
            self._build_val()

        self.targets = [y for _, y in self.samples]

    def _build_train(self) -> None:
        train_dir = self.root / "train"
        for wnid in self.wnids:
            img_dir = train_dir / wnid / "images"
            if not img_dir.exists():
                continue
            for p in img_dir.glob("*.JPEG"):
                self.samples.append((str(p), self.class_to_idx[wnid]))

    def _build_val(self) -> None:
        val_dir = self.root / "val"
        anno = val_dir / "val_annotations.txt"
        img_dir = val_dir / "images"
        if not anno.exists():
            raise FileNotFoundError(f"Cannot find {anno}")

        lines = [l.strip().split("\t") for l in anno.read_text().splitlines() if l.strip()]
        for parts in lines:
            img_name, wnid = parts[0], parts[1]
            if wnid not in self.class_to_idx:
                continue
            img_path = img_dir / img_name
            if img_path.exists():
                self.samples.append((str(img_path), self.class_to_idx[wnid]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, y = self.samples[index]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y
