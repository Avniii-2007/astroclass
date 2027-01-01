"""Regenerate publication-grade statistical visuals from saved evaluation JSONs."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np

from src.metadata import GALAXY_CLASSES, NUM_CLASSES, SHORT_CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
RESULTS_PLOTS = ROOT / "results" / "plots"

# Cohesive Deep Observatory Theme
BG = "#060913"
PANEL = "#0c1222"
BORDER = "#1e293b"
GRID = "#1e293b"
TEXT = "#f8fafc"
MUTED = "#94a3b8"
SUBTLE = "#64748b"

CYAN = "#22d3ee"
INDIGO = "#818cf8"
VIOLET = "#c084fc"
EMERALD = "#34d399"
AMBER = "#fbbf24"
CORAL = "#fb7185"
BLUE = "#38bdf8"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": BORDER,
        "axes.linewidth": 0.9,
        "xtick.color": MUTED,
        "ytick.color": TEXT,
        "text.color": TEXT,
        "savefig.facecolor": BG,
        "figure.facecolor": BG,
    }
)

COSMIC_CMAP = LinearSegmentedColormap.from_list(
    "cosmic_heat",
    ["#090e1f", "#1e1b4b", "#4c1d95", "#9333ea", "#ec4899", "#fb923c", "#fef08a"],
)


def _style_ax(ax, grid_axis: str = "both") -> None:
    ax.set_facecolor(PANEL)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(BORDER)
        ax.spines[sp].set_linewidth(0.9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="--", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)


def generate_class_distribution(hdf5_sum: dict, split_sum: dict) -> None:
    dist = hdf5_sum["class_distribution"]
    total = hdf5_sum["total_images"]
    names = [f"{d['class_id']}  {d['short_name']}" for d in dist]
    counts = np.array([d["count"] for d in dist])
    pcts = np.array([d["percentage"] for d in dist])
    colors = [GALAXY_CLASSES[d["class_id"]].color_hex for d in dist]

    tr_c = np.array(split_sum["train_class_counts"])
    va_c = np.array(split_sum["val_class_counts"])
    te_c = np.array(split_sum["test_class_counts"])

    fig = plt.figure(figsize=(15.5, 6.8), facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.35, 1.0], wspace=0.22)

    fig.suptitle(
        "Galaxy10 DECaLS — Class Balance & Stratified Split Overview",
        fontsize=16,
        fontweight="bold",
        color=TEXT,
        x=0.05,
        ha="left",
        y=0.97,
    )
    fig.text(
        0.05,
        0.915,
        f"Total = {total:,} galaxies across 10 morphological classes  •  "
        f"Imbalance Ratio = {hdf5_sum['imbalance_ratio_max_min']}× (Class 2 vs. Class 4)  •  "
        f"Mean = {counts.mean():,.0f} / class",
        fontsize=10.5,
        color=MUTED,
    )

    y = np.arange(NUM_CLASSES)[::-1]

    # Left: Class distribution bars
    ax1 = fig.add_subplot(gs[0])
    _style_ax(ax1, "x")
    bars = ax1.barh(y, counts, color=colors, height=0.68, edgecolor="#0f172a", linewidth=0.6)
    ax1.axvline(counts.mean(), color=AMBER, linestyle=":", linewidth=1.6, alpha=0.9)
    ax1.text(
        counts.mean() + 35,
        NUM_CLASSES - 0.38,
        f"Mean ({counts.mean():,.0f})",
        color=AMBER,
        fontsize=8.5,
        fontweight="bold",
    )
    for bar, c, p in zip(bars, counts, pcts):
        ax1.text(
            bar.get_width() + 45,
            bar.get_y() + bar.get_height() / 2,
            f"{c:,}  ({p:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=TEXT,
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=10, fontweight="bold", color=TEXT)
    ax1.set_xlim(0, counts.max() * 1.27)
    ax1.set_xlabel("Number of Galaxies", color=MUTED, fontsize=10, labelpad=8)
    ax1.set_ylabel("Galaxy Morphology Class", color=MUTED, fontsize=10, labelpad=8)
    ax1.set_title("Total Samples per Class", color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=12)

    # Highlight smallest class callout
    min_idx = int(counts.argmin())
    min_y = y[min_idx]
    ax1.annotate(
        "Rarest class\n(weighted in loss)",
        xy=(counts[min_idx] + 540, min_y),
        xytext=(counts[min_idx] + 840, min_y + 0.08),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
        color=CORAL,
        fontsize=8.5,
        fontweight="bold",
        va="center",
    )

    # Right: Stratified 70 / 15 / 15 split stacked bar
    ax2 = fig.add_subplot(gs[1])
    _style_ax(ax2, "x")
    ax2.barh(y, tr_c, color=INDIGO, height=0.66, label=f"Train (70% • {tr_c.sum():,})", edgecolor=BG, linewidth=0.5)
    ax2.barh(y, va_c, left=tr_c, color=CYAN, height=0.66, label=f"Val (15% • {va_c.sum():,})", edgecolor=BG, linewidth=0.5)
    ax2.barh(
        y,
        te_c,
        left=tr_c + va_c,
        color=EMERALD,
        height=0.66,
        label=f"Test (15% • {te_c.sum():,})",
        edgecolor=BG,
        linewidth=0.5,
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"C{i}" for i in range(NUM_CLASSES)], fontsize=9.5, color=MUTED, fontweight="bold")
    ax2.set_xlim(0, counts.max() * 1.12)
    ax2.set_xlabel("Split Sample Count", color=MUTED, fontsize=10, labelpad=8)
    ax2.set_ylabel("Class ID", color=MUTED, fontsize=10, labelpad=6)
    ax2.set_title("Stratified Train / Val / Test Breakdown", color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=12)
    ax2.legend(
        loc="lower right",
        facecolor="#0b1120",
        edgecolor=BORDER,
        labelcolor=TEXT,
        fontsize=8.8,
        framealpha=0.95,
    )

    plt.subplots_adjust(left=0.145, right=0.97, top=0.83, bottom=0.12)
    fig.savefig(OUTPUTS / "class_distribution.png", dpi=175, facecolor=BG)
    plt.close(fig)


def generate_training_curves(model_name: str, hist: dict) -> None:
    epochs = np.array([e["epoch"] for e in hist["epochs"]])
    tr_loss = np.array([e["train_loss"] for e in hist["epochs"]])
    va_loss = np.array([e["val_loss"] for e in hist["epochs"]])
    tr_acc = np.array([e["train_acc"] * 100 for e in hist["epochs"]])
    va_acc = np.array([e["val_acc"] * 100 for e in hist["epochs"]])
    va_f1 = np.array([e["val_macro_f1"] * 100 for e in hist["epochs"]])
    best_ep = int(hist["best_epoch"])
    best_idx = int(np.where(epochs == best_ep)[0][0])
    warmup = int(hist.get("warmup_epochs", 0))

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), facecolor=BG)
    fig.suptitle(
        f"{hist['display_name']} — Training Dynamics",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT,
        x=0.05,
        ha="left",
        y=0.965,
    )
    fig.text(
        0.05,
        0.905,
        f"Best Epoch: {best_ep}/{len(epochs)}  •  "
        f"Val Accuracy: {va_acc[best_idx]:.2f}%  •  "
        f"Val Macro F1: {va_f1[best_idx]:.2f}%  •  "
        f"Val Loss: {va_loss[best_idx]:.4f}  •  "
        f"Params: {hist['total_params']:,}",
        fontsize=10,
        color=MUTED,
    )

    for ax in axes:
        _style_ax(ax, "both")
        if warmup > 0:
            ax.axvspan(0.8, warmup + 0.5, color=AMBER, alpha=0.07, label="Head Warmup" if ax is axes[0] else None)
            ax.axvline(warmup + 0.5, color=AMBER, linestyle=":", linewidth=1.2, alpha=0.8)
        ax.axvline(best_ep, color=EMERALD, linestyle="--", linewidth=1.2, alpha=0.75)
        ax.set_xticks(epochs)
        ax.set_xlabel("Epoch", color=MUTED, fontsize=10, labelpad=7)

    # Loss panel
    ax = axes[0]
    ax.fill_between(epochs, tr_loss, va_loss, color=VIOLET, alpha=0.10)
    ax.plot(epochs, tr_loss, "-o", color=CYAN, lw=2.3, markersize=5.5, label="Train Loss")
    ax.plot(epochs, va_loss, "-o", color=CORAL, lw=2.3, markersize=5.5, label="Val Loss")
    ax.scatter([best_ep], [va_loss[best_idx]], s=120, color=EMERALD, edgecolor=TEXT, linewidth=1.5, zorder=5, label=f"Best Checkpoint (Ep {best_ep})")
    ax.set_ylabel("Cross-Entropy Loss", color=MUTED, fontsize=10)
    ax.set_title("Loss Convergence", color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.legend(loc="upper right", facecolor="#0b1120", edgecolor=BORDER, labelcolor=TEXT, fontsize=8.8)

    if warmup > 0:
        ax.text(
            warmup + 0.62,
            ax.get_ylim()[1] * 0.96,
            "Backbone\nUnfrozen →",
            color=AMBER,
            fontsize=8.2,
            fontweight="bold",
            va="top",
        )

    # Accuracy & F1 panel
    ax = axes[1]
    ax.fill_between(epochs, va_f1, va_acc, color=INDIGO, alpha=0.10)
    ax.plot(epochs, tr_acc, "-o", color=CYAN, lw=2.3, markersize=5.5, label="Train Accuracy")
    ax.plot(epochs, va_acc, "-o", color=EMERALD, lw=2.4, markersize=5.5, label="Val Accuracy")
    ax.plot(epochs, va_f1, "--s", color=VIOLET, lw=2.1, markersize=5, label="Val Macro F1")
    ax.scatter([best_ep], [va_acc[best_idx]], s=125, color=EMERALD, edgecolor=TEXT, linewidth=1.5, zorder=5)
    ax.annotate(
        f"Best Val: {va_acc[best_idx]:.1f}%",
        xy=(best_ep, va_acc[best_idx]),
        xytext=(best_ep - 1.65 if best_ep >= len(epochs) - 1 else best_ep + 0.4, va_acc[best_idx] - 9.5),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.2),
        color=EMERALD,
        fontsize=8.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#0b1120", edgecolor=EMERALD, lw=0.9),
    )
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(y_min, max(y_max, tr_acc.max() + 7))
    ax.set_ylabel("Score (%)", color=MUTED, fontsize=10)
    ax.set_title("Accuracy & Macro F1 Trajectory", color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.legend(loc="lower right", facecolor="#0b1120", edgecolor=BORDER, labelcolor=TEXT, fontsize=8.8)

    plt.subplots_adjust(left=0.06, right=0.97, top=0.81, bottom=0.13, wspace=0.19)
    fig.savefig(OUTPUTS / f"curves_{model_name}.png", dpi=175, facecolor=BG)
    plt.close(fig)


def generate_confusion_matrix(model_name: str, ev: dict) -> None:
    cm = np.array(ev["confusion_matrix"], dtype=np.int64)
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    labels = [f"{i}: {SHORT_CLASS_NAMES[i]}" for i in range(NUM_CLASSES)]

    fig = plt.figure(figsize=(18.0, 7.6), facecolor=BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 0.92], wspace=0.58)

    fig.suptitle(
        f"{ev['display_name']} — Confusion Matrix & Top Error Modes",
        fontsize=16,
        fontweight="bold",
        color=TEXT,
        x=0.04,
        ha="left",
        y=0.968,
    )
    fig.text(
        0.04,
        0.916,
        f"Held-out test set (n = {ev['test_samples']:,})  •  "
        f"Accuracy: {ev['accuracy']*100:.2f}%  •  "
        f"Top-3: {ev['top3_accuracy']*100:.2f}%  •  "
        f"Macro F1: {ev['macro_f1']*100:.2f}%",
        fontsize=10.5,
        color=MUTED,
    )

    # Left: Normalized Recall (%) with raw counts as subtle subtitle
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor(PANEL)
    im = ax1.imshow(cm_norm, interpolation="nearest", cmap=COSMIC_CMAP, vmin=0, vmax=100)
    ticks = np.arange(NUM_CLASSES)
    ax1.set_xticks(ticks)
    ax1.set_yticks(ticks)
    ax1.set_xticklabels(labels, rotation=36, ha="right", color=TEXT, fontsize=8.8)
    ax1.set_yticklabels(labels, color=TEXT, fontsize=8.8, fontweight="bold")
    ax1.set_xlabel("Predicted Class", color=MUTED, fontsize=10, labelpad=8)
    ax1.set_ylabel("True Class", color=MUTED, fontsize=10, labelpad=8)
    ax1.set_title("Row-Normalized Recall (%)  [raw count]", color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=12)

    # Crisp dark grid lines between cells
    ax1.set_xticks(np.arange(-0.5, NUM_CLASSES, 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, NUM_CLASSES, 1), minor=True)
    ax1.grid(which="minor", color=BG, linestyle="-", linewidth=1.6)
    ax1.tick_params(which="minor", bottom=False, left=False)

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = cm_norm[i, j]
            cnt = cm[i, j]
            if cnt == 0:
                continue
            txt_color = "#060913" if val >= 62 else TEXT
            weight = "bold" if i == j else "normal"
            ax1.text(
                j,
                i - 0.11,
                f"{val:.0f}%",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.3,
                fontweight=weight,
            )
            ax1.text(
                j,
                i + 0.24,
                f"({cnt})",
                ha="center",
                va="center",
                color="#1e293b" if val >= 62 else MUTED,
                fontsize=6.4,
            )

    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.025)
    cbar.ax.tick_params(colors=MUTED, labelsize=8.5)
    cbar.set_label("Recall (%)", color=MUTED, fontsize=9)
    cbar.outline.set_edgecolor(BORDER)

    # Right: Top 8 Off-Diagonal Confusion Pairs
    ax2 = fig.add_subplot(gs[1])
    _style_ax(ax2, "x")
    pairs = ev["top_confusion_pairs"][:8][::-1]
    pair_labels = [f"{p['true_name']} → {p['pred_name']}" for p in pairs]
    pair_counts = [p["count"] for p in pairs]
    pair_rates = [p["rate_of_true_pct"] for p in pairs]
    y = np.arange(len(pairs))
    bar_colors = [CORAL if r >= 12 else (AMBER if r >= 8 else INDIGO) for r in pair_rates]

    bars = ax2.barh(y, pair_counts, color=bar_colors, height=0.62, edgecolor=BG, linewidth=0.5)
    for bar, cnt, rate in zip(bars, pair_counts, pair_rates):
        ax2.text(
            bar.get_width() + max(pair_counts) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt}  ({rate:.1f}% of true)",
            va="center",
            ha="left",
            color=TEXT,
            fontsize=8.6,
            fontweight="bold",
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels(pair_labels, fontsize=8.8, color=TEXT)
    ax2.set_xlim(0, max(pair_counts) * 1.44)
    ax2.set_xlabel("Misclassified Galaxies (Count)", color=MUTED, fontsize=10, labelpad=8)
    ax2.set_ylabel("Confusion Pair (True → Predicted)", color=MUTED, fontsize=10, labelpad=8)
    ax2.set_title("Top 8 Most Frequent Confusions", color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=12)

    plt.subplots_adjust(left=0.11, right=0.975, top=0.82, bottom=0.16)
    fig.savefig(OUTPUTS / f"confusion_matrix_{model_name}.png", dpi=175, facecolor=BG)
    plt.close(fig)


def generate_model_comparison(ev_cnn: dict, ev_res: dict) -> None:
    fig = plt.figure(figsize=(17.2, 9.2), facecolor=BG)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.33)

    fig.suptitle(
        "AstroClass — Basic CNN vs. ResNet18 Transfer Learning Benchmark",
        fontsize=17,
        fontweight="bold",
        color=TEXT,
        x=0.045,
        ha="left",
        y=0.972,
    )
    fig.text(
        0.045,
        0.928,
        f"Evaluated on the identical stratified held-out test set (n = {ev_res['test_samples']:,} galaxies)  •  "
        f"ResNet18 gains +{(ev_res['accuracy']-ev_cnn['accuracy'])*100:.1f} pts Accuracy & "
        f"+{(ev_res['macro_f1']-ev_cnn['macro_f1'])*100:.1f} pts Macro F1",
        fontsize=10.5,
        color=MUTED,
    )

    # Panel A (Top Left): Overall Metrics with Delta Annotations
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1, "y")
    metrics = [
        ("accuracy", "Accuracy"),
        ("top3_accuracy", "Top-3\nAcc"),
        ("macro_precision", "Macro\nPrecision"),
        ("macro_recall", "Macro\nRecall"),
        ("macro_f1", "Macro\nF1"),
        ("weighted_f1", "Weighted\nF1"),
    ]
    x = np.arange(len(metrics))
    w = 0.36
    c_vals = [ev_cnn[k] * 100 for k, _ in metrics]
    r_vals = [ev_res[k] * 100 for k, _ in metrics]

    b1 = ax1.bar(x - w / 2, c_vals, w, color=BLUE, label="Basic CNN (Scratch)", edgecolor=BG, linewidth=0.6)
    b2 = ax1.bar(x + w / 2, r_vals, w, color=VIOLET, label="ResNet18 (Transfer)", edgecolor=BG, linewidth=0.6)

    for bar, v in zip(b1, c_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, color=BLUE, fontweight="bold")
    for bar, cv, rv in zip(b2, c_vals, r_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, rv + 1.2, f"{rv:.1f}%", ha="center", va="bottom", fontsize=7.8, color=TEXT, fontweight="bold")
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            rv + 6.8,
            f"+{rv - cv:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=EMERALD,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics], color=TEXT, fontsize=9)
    ax1.set_ylim(0, 113)
    ax1.set_xlabel("Evaluation Metric", color=MUTED, fontsize=10, labelpad=6)
    ax1.set_ylabel("Score (%)", color=MUTED, fontsize=10)
    ax1.set_title("A. Overall Test-Set Metrics (+gain in emerald)", color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=12)
    ax1.legend(loc="upper left", facecolor="#0b1120", edgecolor=BORDER, labelcolor=TEXT, fontsize=8.8)

    # Panel B (Top Right): Per-Class F1 Dumbbell Chart (sorted by ResNet18 F1)
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2, "x")
    order = sorted(range(NUM_CLASSES), key=lambda i: ev_res["per_class"][i]["f1"])
    y = np.arange(NUM_CLASSES)
    c_f1 = [ev_cnn["per_class"][i]["f1"] * 100 for i in order]
    r_f1 = [ev_res["per_class"][i]["f1"] * 100 for i in order]
    lbls = [f"{i}: {SHORT_CLASS_NAMES[i]}" for i in order]

    for yi, cv, rv in zip(y, c_f1, r_f1):
        ax2.plot([cv, rv], [yi, yi], color="#475569", lw=2.6, zorder=2)
        ax2.text(
            rv + 2.2,
            yi,
            f"{rv:.1f}%  (+{rv - cv:.0f})",
            va="center",
            ha="left",
            fontsize=8.0,
            color=EMERALD,
            fontweight="bold",
        )
    ax2.scatter(c_f1, y, s=90, color=BLUE, edgecolor=BG, linewidth=1.2, zorder=4, label="Basic CNN")
    ax2.scatter(r_f1, y, s=110, color=VIOLET, edgecolor=TEXT, linewidth=0.9, zorder=5, label="ResNet18")
    ax2.set_yticks(y)
    ax2.set_yticklabels(lbls, color=TEXT, fontsize=8.8, fontweight="bold")
    ax2.set_xlim(18, 118)
    ax2.set_xlabel("F1-Score (%)", color=MUTED, fontsize=10)
    ax2.set_ylabel("Galaxy Class", color=MUTED, fontsize=10, labelpad=6)
    ax2.set_title("B. Per-Class F1 Gain (Hardest → Easiest)", color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=12)
    ax2.legend(loc="lower right", facecolor="#0b1120", edgecolor=BORDER, labelcolor=TEXT, fontsize=8.8)

    # Panel C (Bottom Left): ResNet18 Precision vs Recall Bubble Chart
    ax3 = fig.add_subplot(gs[1, 0])
    _style_ax(ax3, "both")
    # F1 iso-lines
    grid_p = np.linspace(0.35, 1.0, 200)
    for f1_lvl in (0.5, 0.7, 0.8, 0.9):
        denom = 2 * grid_p - f1_lvl
        valid = denom > 0
        r_curve = np.where(valid, (f1_lvl * grid_p) / np.where(valid, denom, 1), np.nan)
        r_curve[(r_curve < 0.35) | (r_curve > 1.0)] = np.nan
        ax3.plot(grid_p * 100, r_curve * 100, linestyle=":", color=SUBTLE, linewidth=0.9, alpha=0.65)
        idx_lbl = np.nanargmin(np.abs(r_curve - grid_p))
        if np.isfinite(r_curve[idx_lbl]):
            ax3.text(
                grid_p[idx_lbl] * 100 + 0.5,
                r_curve[idx_lbl] * 100 - 1.5,
                f"F1={int(f1_lvl*100)}",
                fontsize=7.2,
                color=SUBTLE,
            )

    # Clean non-overlapping annotated callouts for Panel C
    offsets = {
        0: (45.0, 62.5),
        1: (76.0, 86.2),
        2: (82.0, 96.5),
        3: (97.5, 91.5),
        4: (66.5, 91.5),
        5: (82.5, 76.2),
        6: (68.0, 76.0),
        7: (77.5, 62.0),
        8: (96.5, 83.0),
        9: (92.0, 99.8),
    }
    for d in ev_res["per_class"]:
        cid = d["class_id"]
        px, ry = d["precision"] * 100, d["recall"] * 100
        sz = max(d["support"] * 1.05, 70)
        ax3.scatter(px, ry, s=sz, color=GALAXY_CLASSES[cid].color_hex, alpha=0.88, edgecolor=TEXT, linewidth=0.9, zorder=4)
        tx, ty = offsets[cid]
        ax3.annotate(
            f"C{cid}: {SHORT_CLASS_NAMES[cid]}",
            xy=(px, ry),
            xytext=(tx, ty),
            ha="center",
            va="center",
            fontsize=7.3,
            color=TEXT,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.75, shrinkA=2, shrinkB=5),
            zorder=5,
        )
    ax3.set_xlim(38, 106)
    ax3.set_ylim(50, 104)
    ax3.set_xlabel("Precision (%)", color=MUTED, fontsize=10)
    ax3.set_ylabel("Recall (%)", color=MUTED, fontsize=10)
    ax3.set_title("C. ResNet18 Precision vs. Recall (Bubble = Test Support)", color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=12)

    # Panel D (Bottom Right): Per-Class Gain Magnitude (ResNet18 - CNN)
    ax4 = fig.add_subplot(gs[1, 1])
    _style_ax(ax4, "x")
    gains = [(i, (ev_res["per_class"][i]["f1"] - ev_cnn["per_class"][i]["f1"]) * 100) for i in range(NUM_CLASSES)]
    gains.sort(key=lambda t: t[1])
    gy = np.arange(NUM_CLASSES)
    gvals = [g for _, g in gains]
    gnms = [f"{i}: {SHORT_CLASS_NAMES[i]}" for i, _ in gains]
    gcolors = [EMERALD if g >= 30 else (CYAN if g >= 20 else AMBER) for g in gvals]
    bars = ax4.barh(gy, gvals, color=gcolors, height=0.64, edgecolor=BG, linewidth=0.5)
    for bar, g in zip(bars, gvals):
        ax4.text(bar.get_width() + 0.9, bar.get_y() + bar.get_height() / 2, f"+{g:.1f} pts", va="center", ha="left", fontsize=8.3, fontweight="bold", color=TEXT)
    ax4.set_yticks(gy)
    ax4.set_yticklabels(gnms, fontsize=8.8, color=TEXT, fontweight="bold")
    ax4.set_xlim(0, max(gvals) * 1.24)
    ax4.set_xlabel("F1-Score Improvement over Basic CNN (Percentage Points)", color=MUTED, fontsize=10)
    ax4.set_ylabel("Galaxy Class", color=MUTED, fontsize=10, labelpad=6)
    ax4.set_title("D. Transfer Learning Lift by Galaxy Class", color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=12)

    plt.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.08)
    fig.savefig(OUTPUTS / "model_comparison.png", dpi=175, facecolor=BG)
    plt.close(fig)


def main() -> None:
    RESULTS_PLOTS.mkdir(parents=True, exist_ok=True)
    hdf5_sum = json.loads((OUTPUTS / "hdf5_summary.json").read_text())
    split_sum = json.loads((OUTPUTS / "split_summary.json").read_text())
    hist_cnn = json.loads((OUTPUTS / "history_cnn.json").read_text())
    hist_res = json.loads((OUTPUTS / "history_resnet18.json").read_text())
    ev_cnn = json.loads((OUTPUTS / "eval_cnn.json").read_text())
    ev_res = json.loads((OUTPUTS / "eval_resnet18.json").read_text())

    generate_class_distribution(hdf5_sum, split_sum)
    generate_training_curves("cnn", hist_cnn)
    generate_training_curves("resnet18", hist_res)
    generate_confusion_matrix("cnn", ev_cnn)
    generate_confusion_matrix("resnet18", ev_res)
    generate_model_comparison(ev_cnn, ev_res)

    for png in (
        "class_distribution.png",
        "curves_cnn.png",
        "curves_resnet18.png",
        "confusion_matrix_cnn.png",
        "confusion_matrix_resnet18.png",
        "model_comparison.png",
    ):
        shutil.copy2(OUTPUTS / png, RESULTS_PLOTS / png)
    print("All 6 statistical images regenerated and synced to outputs/ and results/plots/!")


if __name__ == "__main__":
    main()
