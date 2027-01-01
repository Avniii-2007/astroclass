"""Phase 4: Evaluate trained models on the held-out test set and compare them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.dataset import (
    DEFAULT_CACHE_IMAGES,
    DEFAULT_CACHE_LABELS,
    DEFAULT_SPLITS,
    get_dataloaders,
)
from src.metadata import GALAXY_CLASSES, NUM_CLASSES, SHORT_CLASS_NAMES
from src.models import get_device, load_trained_model

DEFAULT_MODELS_DIR = Path("models")
DEFAULT_OUTPUTS_DIR = Path("outputs")


@torch.no_grad()
def predict_loader(model, loader, device: torch.device):
    model.eval()
    all_probs = []
    all_targets = []
    for images, targets in tqdm(loader, desc="Evaluating test set", leave=False):
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.numpy())
    y_probs = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = y_probs.argmax(axis=1)
    return y_true, y_pred, y_probs


def plot_confusion_matrices(cm: np.ndarray, display_name: str, out_path: Path) -> None:
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    labels = [f"{i}: {SHORT_CLASS_NAMES[i]}" for i in range(NUM_CLASSES)]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), facecolor="#0b1020")
    titles = [f"{display_name} — Counts", f"{display_name} — Row-Normalized Recall (%)"]

    for ax, mat, title, is_pct in zip(axes, [cm, cm_norm * 100], titles, [False, True]):
        ax.set_facecolor("#111827")
        im = ax.imshow(mat, interpolation="nearest", cmap="magma" if is_pct else "viridis")
        ax.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
        ticks = np.arange(NUM_CLASSES)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(labels, rotation=42, ha="right", color="#e2e8f0", fontsize=8.5)
        ax.set_yticklabels(labels, color="#e2e8f0", fontsize=8.5)
        ax.set_xlabel("Predicted Class", color="#cbd5e1", fontsize=10)
        ax.set_ylabel("True Class", color="#cbd5e1", fontsize=10)

        thresh = mat.max() * 0.52
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                val = mat[i, j]
                txt = f"{val:.0f}%" if is_pct else f"{int(val)}"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    color="#0b1020" if val > thresh else "#f8fafc",
                    fontsize=7.5,
                    fontweight="bold" if i == j else "normal",
                )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(colors="#cbd5e1", labelsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#0b1020")
    plt.close(fig)


def evaluate_model(
    model_name: str,
    models_dir: Path = DEFAULT_MODELS_DIR,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    images_cache: Path = DEFAULT_CACHE_IMAGES,
    labels_cache: Path = DEFAULT_CACHE_LABELS,
    splits_path: Path = DEFAULT_SPLITS,
    batch_size: int = 32,
) -> dict:
    device = get_device()
    ckpt_path = models_dir / f"{model_name}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model, ckpt = load_trained_model(model_name, ckpt_path, device=device)
    display_name = ckpt.get(
        "display_name",
        "Basic CNN (From Scratch)" if model_name == "cnn" else "ResNet18 (Transfer Learning)",
    )

    loaders, _, _ = get_dataloaders(
        images_cache=images_cache,
        labels_cache=labels_cache,
        splits_path=splits_path,
        batch_size=batch_size,
        num_workers=0,
        preload_in_ram=False,
    )

    y_true, y_pred, y_probs = predict_loader(model, loaders["test"], device)

    acc = float(accuracy_score(y_true, y_pred))
    top3_correct = np.any(np.argsort(y_probs, axis=1)[:, -3:] == y_true[:, None], axis=1)
    top3_acc = float(top3_correct.mean())

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    plot_confusion_matrices(cm, display_name, outputs_dir / f"confusion_matrix_{model_name}.png")

    per_class = []
    for cid in range(NUM_CLASSES):
        row = cm[cid].copy()
        row[cid] = 0
        top_conf_id = int(row.argmax())
        top_conf_cnt = int(row[top_conf_id])
        per_class.append(
            {
                "class_id": cid,
                "name": GALAXY_CLASSES[cid].name,
                "short_name": SHORT_CLASS_NAMES[cid],
                "support": int(supp[cid]),
                "precision": round(float(p_cls[cid]), 4),
                "recall": round(float(r_cls[cid]), 4),
                "f1": round(float(f1_cls[cid]), 4),
                "most_confused_with_id": top_conf_id if top_conf_cnt > 0 else None,
                "most_confused_with_name": SHORT_CLASS_NAMES[top_conf_id] if top_conf_cnt > 0 else None,
                "most_confused_count": top_conf_cnt,
            }
        )

    # Identify hardest classes sorted by ascending F1
    hardest_classes = sorted(per_class, key=lambda d: d["f1"])[:4]

    # Top off-diagonal confusion pairs across the entire test set
    confusion_pairs = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append(
                    {
                        "true_id": i,
                        "true_name": SHORT_CLASS_NAMES[i],
                        "pred_id": j,
                        "pred_name": SHORT_CLASS_NAMES[j],
                        "count": int(cm[i, j]),
                        "rate_of_true_pct": round(100.0 * int(cm[i, j]) / max(int(cm[i].sum()), 1), 1),
                    }
                )
    confusion_pairs.sort(key=lambda d: d["count"], reverse=True)

    result = {
        "model_name": model_name,
        "display_name": display_name,
        "best_epoch": ckpt.get("epoch"),
        "test_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(p_wt), 4),
        "weighted_recall": round(float(r_wt), 4),
        "weighted_f1": round(float(f1_wt), 4),
        "per_class": per_class,
        "hardest_classes": hardest_classes,
        "top_confusion_pairs": confusion_pairs[:10],
        "confusion_matrix": cm.tolist(),
    }

    with open(outputs_dir / f"eval_{model_name}.json", "w") as out_f:
        json.dump(result, out_f, indent=2)

    print(f"\n=== Test Evaluation: {display_name} ===")
    print(f"  Accuracy:       {acc*100:.2f}% (Top-3: {top3_acc*100:.2f}%)")
    print(f"  Macro P/R/F1:   {p_macro*100:.2f}% / {r_macro*100:.2f}% / {f1_macro*100:.2f}%")
    print(f"  Weighted F1:    {f1_wt*100:.2f}%")
    print("  Hardest classes (lowest F1):")
    for hc in hardest_classes[:3]:
        print(
            f"    - {hc['class_id']}: {hc['short_name']} (F1={hc['f1']*100:.1f}%, "
            f"n={hc['support']}, confused w/ {hc['most_confused_with_name']}: {hc['most_confused_count']})"
        )
    return result


def plot_comparison(results: Dict[str, dict], outputs_dir: Path) -> None:
    if len(results) < 2:
        return
    names = list(results.keys())
    display = [results[k]["display_name"] for k in names]
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("top3_accuracy", "Top-3 Acc"),
        ("macro_precision", "Macro Prec"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), facecolor="#0b1020")
    palette = ["#38bdf8", "#a855f7", "#22c55e"]

    # Panel 1: Overall metrics
    ax = axes[0]
    ax.set_facecolor("#111827")
    x = np.arange(len(metric_keys))
    width = 0.36
    for idx, k in enumerate(names):
        vals = [results[k][mk] * 100 for mk, _ in metric_keys]
        bars = ax.bar(x + (idx - 0.5) * width, vals, width, label=display[idx], color=palette[idx])
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.8,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                color="#f8fafc",
                fontsize=7.5,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metric_keys], color="#e2e8f0", fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)", color="#cbd5e1")
    ax.set_title("Overall Test-Set Comparison", color="#f8fafc", fontweight="bold", pad=10)
    ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.45)
    ax.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc")
    ax.tick_params(colors="#cbd5e1")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#475569")

    # Panel 2: Per-class F1
    ax = axes[1]
    ax.set_facecolor("#111827")
    xc = np.arange(NUM_CLASSES)
    for idx, k in enumerate(names):
        f1s = [d["f1"] * 100 for d in results[k]["per_class"]]
        ax.bar(xc + (idx - 0.5) * width, f1s, width, label=display[idx], color=palette[idx])
    ax.set_xticks(xc)
    ax.set_xticklabels([f"{i}:{SHORT_CLASS_NAMES[i][:8]}" for i in range(NUM_CLASSES)], rotation=38, ha="right", color="#e2e8f0", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_ylabel("F1-Score (%)", color="#cbd5e1")
    ax.set_title("Per-Class F1-Score Comparison", color="#f8fafc", fontweight="bold", pad=10)
    ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.45)
    ax.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc")
    ax.tick_params(colors="#cbd5e1")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#475569")

    plt.tight_layout()
    fig.savefig(outputs_dir / "model_comparison.png", dpi=160, facecolor="#0b1020")
    plt.close(fig)

    best_model = max(names, key=lambda k: results[k]["macro_f1"])
    comparison = {
        "best_model": best_model,
        "models": {
            k: {
                "display_name": results[k]["display_name"],
                "accuracy": results[k]["accuracy"],
                "top3_accuracy": results[k]["top3_accuracy"],
                "macro_precision": results[k]["macro_precision"],
                "macro_recall": results[k]["macro_recall"],
                "macro_f1": results[k]["macro_f1"],
                "weighted_f1": results[k]["weighted_f1"],
            }
            for k in names
        },
    }
    with open(outputs_dir / "model_comparison.json", "w") as out_f:
        json.dump(comparison, out_f, indent=2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained galaxy classifiers.")
    parser.add_argument("--model", choices=["cnn", "resnet18", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    results = {}
    targets: List[str] = ["cnn", "resnet18"] if args.model == "both" else [args.model]
    for m in targets:
        results[m] = evaluate_model(m, batch_size=args.batch_size)
    if len(results) >= 2:
        plot_comparison(results, DEFAULT_OUTPUTS_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
