"""Phase 2: Preprocessing, augmentation, stratified splitting, and PyTorch Datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from src.metadata import IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES

DEFAULT_H5 = Path("data/Galaxy10_DECals.h5")
DEFAULT_CACHE_IMAGES = Path("data/images_224.npy")
DEFAULT_CACHE_LABELS = Path("data/labels.npy")
DEFAULT_SPLITS = Path("outputs/splits.npz")
IMG_SIZE = 224


def get_transforms(img_size: int = IMG_SIZE) -> Dict[str, transforms.Compose]:
    """Build train/eval/inference torchvision transforms.

    Astronomical images have no canonical orientation, so full 360-degree
    rotations and horizontal/vertical flips preserve galaxy morphology.
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=180,
                translate=(0.04, 0.04),
                scale=(0.92, 1.08),
            ),
            transforms.ToTensor(),
            normalize,
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    return {"train": train_tf, "val": eval_tf, "test": eval_tf}


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalized CHW tensor back to uint8 HWC RGB image."""
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(3, 1, 1)
    img = (tensor.detach().cpu() * std + mean).clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)


def prepare_cache_and_splits(
    h5_path: Path = DEFAULT_H5,
    images_cache: Path = DEFAULT_CACHE_IMAGES,
    labels_cache: Path = DEFAULT_CACHE_LABELS,
    splits_path: Path = DEFAULT_SPLITS,
    img_size: int = IMG_SIZE,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    force: bool = False,
) -> dict:
    """Resize images once to 224x224 uint8 cache and create stratified splits."""
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, "Ratios must sum to 1."
    images_cache.parent.mkdir(parents=True, exist_ok=True)
    splits_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        labels = np.asarray(f["ans"], dtype=np.int64)
        n = len(labels)
        if force or not (images_cache.exists() and labels_cache.exists()):
            print(f"Pre-resizing {n:,} images from {h5_path} to {img_size}x{img_size}...")
            arr = np.empty((n, img_size, img_size, 3), dtype=np.uint8)
            ds = f["images"]
            batch = 512
            for start in tqdm(range(0, n, batch), desc="Resizing to 224x224"):
                end = min(start + batch, n)
                chunk = np.asarray(ds[start:end])
                for i in range(end - start):
                    im = Image.fromarray(chunk[i])
                    if im.size != (img_size, img_size):
                        im = im.resize((img_size, img_size), Image.Resampling.BILINEAR)
                    arr[start + i] = np.asarray(im, dtype=np.uint8)
            np.save(images_cache, arr)
            np.save(labels_cache, labels)
            print(f"Saved cached resized images to {images_cache} ({arr.nbytes / 1e9:.2f} GB)")
        else:
            labels = np.load(labels_cache)
            print(f"Using existing resized cache at {images_cache}")

    # Deterministic stratified split: train / (val + test) -> val / test
    all_idx = np.arange(len(labels))
    train_idx, temp_idx = train_test_split(
        all_idx,
        test_size=(val_ratio + test_ratio),
        stratify=labels,
        random_state=seed,
    )
    rel_test = test_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=rel_test,
        stratify=labels[temp_idx],
        random_state=seed,
    )

    np.savez(
        splits_path,
        train_idx=np.sort(train_idx),
        val_idx=np.sort(val_idx),
        test_idx=np.sort(test_idx),
        seed=seed,
    )

    # Compute class weights (inverse frequency, normalized to mean=1) on training split
    train_counts = np.bincount(labels[train_idx], minlength=NUM_CLASSES)
    raw_weights = len(train_idx) / (NUM_CLASSES * np.maximum(train_counts, 1))
    class_weights = (raw_weights / raw_weights.mean()).astype(np.float32)

    split_summary = {
        "seed": seed,
        "img_size": img_size,
        "total": int(len(labels)),
        "train_count": int(len(train_idx)),
        "val_count": int(len(val_idx)),
        "test_count": int(len(test_idx)),
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "augmentation_train": [
            "RandomHorizontalFlip(p=0.5)",
            "RandomVerticalFlip(p=0.5)",
            "RandomAffine(degrees=180, translate=(0.04, 0.04), scale=(0.92, 1.08))",
        ],
        "train_class_counts": [int(c) for c in train_counts],
        "val_class_counts": [int(c) for c in np.bincount(labels[val_idx], minlength=NUM_CLASSES)],
        "test_class_counts": [int(c) for c in np.bincount(labels[test_idx], minlength=NUM_CLASSES)],
        "class_weights_normalized": [round(float(w), 4) for w in class_weights],
    }

    with open(splits_path.parent / "split_summary.json", "w") as out_f:
        json.dump(split_summary, out_f, indent=2)

    print(
        f"Splits saved to {splits_path} -> "
        f"train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}"
    )
    return split_summary


class GalaxyMemmapDataset(Dataset):
    """Fast PyTorch Dataset backed by the cached 224x224 uint8 numpy array."""

    def __init__(
        self,
        images_path: Path,
        labels_path: Path,
        indices: np.ndarray,
        transform: transforms.Compose | None = None,
        preload_in_ram: bool = False,
        return_raw_uint8: bool = False,
    ) -> None:
        self.images_path = str(images_path)
        self.labels = np.load(labels_path)[indices].astype(np.int64)
        self.indices = indices
        self.transform = transform
        self.return_raw_uint8 = return_raw_uint8
        self._images = None
        if preload_in_ram:
            full = np.load(self.images_path)
            self._images = full[indices].copy()
        else:
            self._images = np.load(self.images_path, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if isinstance(self._images, np.memmap):
            img_arr = np.array(self._images[self.indices[idx]], copy=True)
        else:
            img_arr = self._images[idx]
        if self.return_raw_uint8:
            return torch.from_numpy(img_arr), int(self.labels[idx])
        img = Image.fromarray(img_arr)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def get_dataloaders(
    images_cache: Path = DEFAULT_CACHE_IMAGES,
    labels_cache: Path = DEFAULT_CACHE_LABELS,
    splits_path: Path = DEFAULT_SPLITS,
    batch_size: int = 32,
    num_workers: int = 0,
    img_size: int = IMG_SIZE,
    preload_in_ram: bool = True,
    return_raw_uint8: bool = False,
) -> Tuple[Dict[str, DataLoader], np.ndarray, dict]:
    """Return train/val/test DataLoaders, class weights, and split indices."""
    tfs = get_transforms(img_size)
    splits = np.load(splits_path)
    split_dict = {
        "train": splits["train_idx"],
        "val": splits["val_idx"],
        "test": splits["test_idx"],
    }

    labels_all = np.load(labels_cache)
    train_counts = np.bincount(labels_all[split_dict["train"]], minlength=NUM_CLASSES)
    raw_weights = len(split_dict["train"]) / (NUM_CLASSES * np.maximum(train_counts, 1))
    class_weights = (raw_weights / raw_weights.mean()).astype(np.float32)

    loaders = {}
    for split_name, idxs in split_dict.items():
        ds = GalaxyMemmapDataset(
            images_path=images_cache,
            labels_path=labels_cache,
            indices=idxs,
            transform=None if return_raw_uint8 else tfs[split_name],
            preload_in_ram=preload_in_ram,
            return_raw_uint8=return_raw_uint8,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=False,
        )

    return loaders, class_weights, split_dict


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess Galaxy10 DECaLS and build splits.")
    parser.add_argument("--h5", type=Path, default=DEFAULT_H5)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare_cache_and_splits(h5_path=args.h5, img_size=args.img_size, seed=args.seed, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
