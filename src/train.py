"""Phase 3: Fast GPU-augmented training for BasicCNN and pretrained ResNet18."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.dataset import (
    DEFAULT_CACHE_IMAGES,
    DEFAULT_CACHE_LABELS,
    DEFAULT_SPLITS,
    get_dataloaders,
)
from src.metadata import IMAGENET_MEAN, IMAGENET_STD
from src.models import build_model, count_parameters, get_device

DEFAULT_MODELS_DIR = Path("models")
DEFAULT_OUTPUTS_DIR = Path("outputs")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_batch(
    images_uint8: torch.Tensor,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    augment: bool,
) -> torch.Tensor:
    """Move uint8 HWC batch to device, optionally augment (flip + 360° rot), normalize."""
    x = images_uint8.to(device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    if augment:
        b = x.size(0)
        hf = torch.rand(b, device=device) < 0.5
        if hf.any():
            x[hf] = torch.flip(x[hf], dims=[3])
        vf = torch.rand(b, device=device) < 0.5
        if vf.any():
            x[vf] = torch.flip(x[vf], dims=[2])
        ang = torch.rand(b, device=device) * (2.0 * torch.pi)
        scale = torch.empty(b, device=device).uniform_(0.92, 1.08)
        tx = torch.empty(b, device=device).uniform_(-0.08, 0.08)  # normalized coords ~ ±4%
        ty = torch.empty(b, device=device).uniform_(-0.08, 0.08)
        c, s = torch.cos(ang) / scale, torch.sin(ang) / scale
        theta = torch.zeros(b, 2, 3, device=device, dtype=x.dtype)
        theta[:, 0, 0] = c
        theta[:, 0, 1] = -s
        theta[:, 1, 0] = s
        theta[:, 1, 1] = c
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return (x - mean_t) / std_t


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    optimizer=None,
    use_amp: bool = False,
    desc: str = "",
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    amp_device = device.type if device.type in ("cuda", "mps") else "cpu"
    pbar = tqdm(loader, desc=desc, leave=False)
    for images_u8, targets in pbar:
        images = prepare_batch(images_u8, device, mean_t, std_t, augment=is_train)
        targets = targets.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.autocast(device_type=amp_device, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits.float(), targets)
            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        preds = logits.argmax(dim=1).detach().cpu().numpy()
        all_preds.append(preds)
        all_targets.append(targets.detach().cpu().numpy())
        pbar.set_postfix(loss=f"{total_loss / total_samples:.4f}")

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    return {
        "loss": round(total_loss / max(total_samples, 1), 5),
        "accuracy": round(acc, 5),
        "macro_f1": round(macro_f1, 5),
    }


def plot_training_curves(history: dict, out_path: Path) -> None:
    epochs = [e["epoch"] for e in history["epochs"]]
    train_loss = [e["train_loss"] for e in history["epochs"]]
    val_loss = [e["val_loss"] for e in history["epochs"]]
    train_acc = [e["train_acc"] * 100 for e in history["epochs"]]
    val_acc = [e["val_acc"] * 100 for e in history["epochs"]]
    val_f1 = [e["val_macro_f1"] * 100 for e in history["epochs"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="#0b1020")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(color="#334155", linestyle="--", alpha=0.45)
        ax.tick_params(colors="#cbd5e1")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            ax.spines[spine].set_color("#475569")

    axes[0].plot(epochs, train_loss, "-o", color="#38bdf8", label="Train Loss", markersize=4)
    axes[0].plot(epochs, val_loss, "-o", color="#f97316", label="Val Loss", markersize=4)
    axes[0].set_title(f"{history['display_name']} — Loss", color="#f8fafc", fontweight="bold")
    axes[0].set_xlabel("Epoch", color="#cbd5e1")
    axes[0].set_ylabel("Cross-Entropy Loss", color="#cbd5e1")
    axes[0].legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc")

    axes[1].plot(epochs, train_acc, "-o", color="#38bdf8", label="Train Acc (%)", markersize=4)
    axes[1].plot(epochs, val_acc, "-o", color="#22c55e", label="Val Acc (%)", markersize=4)
    axes[1].plot(epochs, val_f1, "--s", color="#a78bfa", label="Val Macro F1 (%)", markersize=4)
    axes[1].set_title(f"{history['display_name']} — Accuracy & Macro F1", color="#f8fafc", fontweight="bold")
    axes[1].set_xlabel("Epoch", color="#cbd5e1")
    axes[1].set_ylabel("Score (%)", color="#cbd5e1")
    axes[1].legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#0b1020")
    plt.close(fig)


def train_model(
    model_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float = 1e-4,
    class_weight_mode: str = "sqrt",
    warmup_epochs: int = 2,
    num_workers: int = 0,
    seed: int = 42,
    images_cache: Path = DEFAULT_CACHE_IMAGES,
    labels_cache: Path = DEFAULT_CACHE_LABELS,
    splits_path: Path = DEFAULT_SPLITS,
    models_dir: Path = DEFAULT_MODELS_DIR,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    preload_in_ram: bool = True,
) -> dict:
    set_seed(seed)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    use_amp = device.type in ("cuda", "mps") and model_name == "resnet18"
    display_name = "Basic CNN (From Scratch)" if model_name == "cnn" else "ResNet18 (Transfer Learning)"
    print(f"\n=== Training {display_name} on device={device} (amp={use_amp}) ===")

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    loaders, raw_weights, _ = get_dataloaders(
        images_cache=images_cache,
        labels_cache=labels_cache,
        splits_path=splits_path,
        batch_size=batch_size,
        num_workers=num_workers,
        preload_in_ram=preload_in_ram,
        return_raw_uint8=True,
    )

    model = build_model(model_name, pretrained=(model_name == "resnet18"))
    total_params, trainable_params = count_parameters(model)
    model.to(device)
    print(f"Parameters: total={total_params:,}, trainable={trainable_params:,}")

    if class_weight_mode == "sqrt":
        w = np.sqrt(raw_weights)
        w = w / w.mean()
        weight_tensor = torch.tensor(w, dtype=torch.float32, device=device)
    elif class_weight_mode == "full":
        weight_tensor = torch.tensor(raw_weights, dtype=torch.float32, device=device)
    else:
        weight_tensor = None

    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.05)

    # For ResNet18: freeze backbone during warmup_epochs, then fine-tune full network
    if model_name == "resnet18" and warmup_epochs > 0:
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("fc.")
        optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=lr * 2.0, weight_decay=weight_decay)
        scheduler = None
    elif model_name == "resnet18":
        backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
        head_params = [p for n, p in model.named_parameters() if n.startswith("fc.")]
        optimizer = AdamW(
            [{"params": backbone_params, "lr": lr * 0.35}, {"params": head_params, "lr": lr}],
            weight_decay=weight_decay,
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)
    else:
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    best_score = -1.0
    best_epoch = 0
    best_ckpt_path = models_dir / f"{model_name}_best.pt"
    epoch_records: List[dict] = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # Unfreeze ResNet18 backbone right after warmup completes
        if model_name == "resnet18" and warmup_epochs > 0 and epoch == warmup_epochs + 1:
            print("  -> Unfreezing ResNet18 backbone for full fine-tuning!")
            for p in model.parameters():
                p.requires_grad = True
            backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
            head_params = [p for n, p in model.named_parameters() if n.startswith("fc.")]
            optimizer = AdamW(
                [{"params": backbone_params, "lr": lr * 0.4}, {"params": head_params, "lr": lr}],
                weight_decay=weight_decay,
            )
            scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs - warmup_epochs, 1), eta_min=lr * 0.02)

        t0 = time.time()
        tr = run_epoch(
            model,
            loaders["train"],
            criterion,
            device,
            mean_t,
            std_t,
            optimizer=optimizer,
            use_amp=use_amp,
            desc=f"[{model_name}] Epoch {epoch}/{epochs} (train)",
        )
        va = run_epoch(
            model,
            loaders["val"],
            criterion,
            device,
            mean_t,
            std_t,
            optimizer=None,
            use_amp=use_amp,
            desc=f"[{model_name}] Epoch {epoch}/{epochs} (val)",
        )
        if scheduler is not None:
            scheduler.step()
        elapsed = time.time() - t0

        selection_score = 0.5 * va["accuracy"] + 0.5 * va["macro_f1"]
        is_best = selection_score > best_score
        if is_best:
            best_score = selection_score
            best_epoch = epoch
            torch.save(
                {
                    "model_name": model_name,
                    "display_name": display_name,
                    "epoch": epoch,
                    "val_accuracy": va["accuracy"],
                    "val_macro_f1": va["macro_f1"],
                    "val_loss": va["loss"],
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )

        rec = {
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_acc": tr["accuracy"],
            "train_macro_f1": tr["macro_f1"],
            "val_loss": va["loss"],
            "val_acc": va["accuracy"],
            "val_macro_f1": va["macro_f1"],
            "selection_score": round(selection_score, 5),
            "lr": round(optimizer.param_groups[-1]["lr"], 7),
            "seconds": round(elapsed, 1),
            "is_best": is_best,
        }
        epoch_records.append(rec)
        star = " *BEST*" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"Train loss={tr['loss']:.4f} acc={tr['accuracy']*100:.2f}% | "
            f"Val loss={va['loss']:.4f} acc={va['accuracy']*100:.2f}% macroF1={va['macro_f1']*100:.2f}%{star}",
            flush=True,
        )

    total_time = time.time() - start_time
    history = {
        "model_name": model_name,
        "display_name": display_name,
        "device": str(device),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "batch_size": batch_size,
        "lr": lr,
        "class_weight_mode": class_weight_mode,
        "warmup_epochs": warmup_epochs if model_name == "resnet18" else 0,
        "best_epoch": best_epoch,
        "best_selection_score": round(best_score, 5),
        "total_train_seconds": round(total_time, 1),
        "checkpoint_path": str(best_ckpt_path),
        "epochs": epoch_records,
    }

    with open(outputs_dir / f"history_{model_name}.json", "w") as out_f:
        json.dump(history, out_f, indent=2)

    plot_training_curves(history, outputs_dir / f"curves_{model_name}.png")
    print(f"Finished {display_name} in {total_time/60:.1f} min. Best epoch={best_epoch}.", flush=True)
    return history


def main() -> int:
    parser = argparse.ArgumentParser(description="Train CNN and/or ResNet18 on Galaxy10 DECaLS.")
    parser.add_argument("--model", choices=["cnn", "resnet18", "both"], default="both")
    parser.add_argument("--epochs-cnn", type=int, default=12)
    parser.add_argument("--epochs-resnet", type=int, default=8)
    parser.add_argument("--warmup-resnet", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-cnn", type=float, default=1.5e-3)
    parser.add_argument("--lr-resnet", type=float, default=6e-4)
    parser.add_argument("--class-weight-mode", choices=["none", "sqrt", "full"], default="sqrt")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.model in ("cnn", "both"):
        train_model(
            model_name="cnn",
            epochs=args.epochs_cnn,
            batch_size=args.batch_size,
            lr=args.lr_cnn,
            class_weight_mode=args.class_weight_mode,
            warmup_epochs=0,
            num_workers=args.num_workers,
            seed=args.seed,
        )
    if args.model in ("resnet18", "both"):
        train_model(
            model_name="resnet18",
            epochs=args.epochs_resnet,
            batch_size=args.batch_size,
            lr=args.lr_resnet,
            class_weight_mode=args.class_weight_mode,
            warmup_epochs=args.warmup_resnet,
            num_workers=args.num_workers,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
