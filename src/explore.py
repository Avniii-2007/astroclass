"""Phase 1: Explore Galaxy10 DECaLS HDF5 structure, samples, and class distribution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.metadata import GALAXY_CLASSES, NUM_CLASSES

DEFAULT_H5 = Path("data/Galaxy10_DECals.h5")
DEFAULT_OUT = Path("outputs")


def inspect_h5_and_export(
    h5_path: Path = DEFAULT_H5,
    output_dir: Path = DEFAULT_OUT,
    samples_per_class_grid: int = 5,
    samples_per_class_app: int = 3,
    seed: int = 42,
) -> dict:
    """Inspect the HDF5 file, generate plots, and export sample galaxies for the app."""
    output_dir.mkdir(parents=True, exist_ok=True)
    app_samples_dir = output_dir / "samples"
    app_samples_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    with h5py.File(h5_path, "r") as f:
        keys = list(f.keys())
        attrs = {k: str(v) for k, v in f.attrs.items()}
        datasets_summary = {}

        for k in keys:
            ds = f[k]
            arr_sample = np.asarray(ds[: min(1000, ds.shape[0])])
            ds_info = {
                "shape": list(ds.shape),
                "dtype": str(ds.dtype),
                "attrs": {ak: str(av) for ak, av in ds.attrs.items()},
            }
            if np.issubdtype(ds.dtype, np.number) and ds.ndim <= 2:
                full = np.asarray(ds)
                finite_mask = np.isfinite(full)
                ds_info["missing_or_nan"] = int((~finite_mask).sum())
                if finite_mask.any():
                    valid = full[finite_mask]
                    ds_info["min"] = float(valid.min())
                    ds_info["max"] = float(valid.max())
                    ds_info["mean"] = float(valid.mean())
                    ds_info["std"] = float(valid.std())
            elif k == "images":
                ds_info["sample_pixel_min"] = int(arr_sample.min())
                ds_info["sample_pixel_max"] = int(arr_sample.max())
                ds_info["sample_pixel_mean_rgb"] = [
                    round(float(arr_sample[..., c].mean()), 2) for c in range(3)
                ]
                ds_info["sample_pixel_std_rgb"] = [
                    round(float(arr_sample[..., c].std()), 2) for c in range(3)
                ]
            datasets_summary[k] = ds_info

        labels = np.asarray(f["ans"], dtype=np.int64)
        total_images = int(len(labels))
        counts = np.bincount(labels, minlength=NUM_CLASSES)

        class_dist = []
        for cid in range(NUM_CLASSES):
            cinfo = GALAXY_CLASSES[cid]
            class_dist.append(
                {
                    "class_id": cid,
                    "name": cinfo.name,
                    "short_name": cinfo.short_name,
                    "hubble_type": cinfo.hubble_type,
                    "count": int(counts[cid]),
                    "percentage": round(100.0 * int(counts[cid]) / total_images, 2),
                }
            )

        summary = {
            "h5_path": str(h5_path),
            "file_size_mb": round(h5_path.stat().st_size / (1024 * 1024), 2),
            "keys": keys,
            "file_attrs": attrs,
            "datasets": datasets_summary,
            "total_images": total_images,
            "imbalance_ratio_max_min": round(float(counts.max() / max(counts.min(), 1)), 2),
            "class_distribution": class_dist,
        }

        with open(output_dir / "hdf5_summary.json", "w") as out_f:
            json.dump(summary, out_f, indent=2)

        # Save class distribution chart
        _plot_class_distribution(class_dist, total_images, output_dir / "class_distribution.png")

        # Save 10 x N sample grid & app sample PNGs with metadata
        images_ds = f["images"]
        meta_keys = [k for k in ("ra", "dec", "redshift", "pxscale") if k in f]
        meta_arrays = {k: np.asarray(f[k]) for k in meta_keys}

        fig, axes = plt.subplots(
            NUM_CLASSES,
            samples_per_class_grid,
            figsize=(samples_per_class_grid * 2.1, NUM_CLASSES * 2.15),
            facecolor="#0b1020",
        )
        fig.suptitle(
            "Galaxy10 DECaLS — Sample Galaxies Across All 10 Morphological Classes",
            fontsize=15,
            fontweight="bold",
            color="#f1f5f9",
            y=0.995,
        )

        app_samples_meta = []
        for cid in range(NUM_CLASSES):
            idxs = np.where(labels == cid)[0]
            chosen = rng.choice(idxs, size=min(samples_per_class_grid, len(idxs)), replace=False)
            cinfo = GALAXY_CLASSES[cid]

            for col in range(samples_per_class_grid):
                ax = axes[cid, col]
                if col < len(chosen):
                    idx = int(chosen[col])
                    img = np.asarray(images_ds[idx])
                    ax.imshow(img)
                    if col == 0:
                        ax.set_ylabel(
                            f"{cid}: {cinfo.short_name}\n(n={int(counts[cid])})",
                            color="#e2e8f0",
                            fontsize=9,
                            fontweight="bold",
                            rotation=0,
                            labelpad=85,
                            va="center",
                        )
                    title_parts = [f"#{idx}"]
                    if "redshift" in meta_arrays and np.isfinite(meta_arrays["redshift"][idx]):
                        z_val = float(meta_arrays["redshift"][idx])
                        if z_val > 0:
                            title_parts.append(f"z={z_val:.3f}")
                    ax.set_title(" | ".join(title_parts), color="#cbd5e1", fontsize=8, pad=2)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#334155")
                    spine.set_linewidth(0.8)

            # Export a few samples per class for the Streamlit app
            for j, idx in enumerate(chosen[:samples_per_class_app]):
                idx = int(idx)
                img = np.asarray(images_ds[idx])
                fname = f"class_{cid}_{j}_idx_{idx}.png"
                Image.fromarray(img).save(app_samples_dir / fname)
                record = {
                    "filename": fname,
                    "path": f"outputs/samples/{fname}",
                    "dataset_index": idx,
                    "true_class": cid,
                    "true_name": cinfo.name,
                    "short_name": cinfo.short_name,
                    "hubble_type": cinfo.hubble_type,
                }
                for mk, marr in meta_arrays.items():
                    val = float(marr[idx])
                    record[mk] = round(val, 5) if np.isfinite(val) else None
                app_samples_meta.append(record)

        plt.tight_layout(rect=[0.07, 0.0, 1.0, 0.985])
        fig.savefig(output_dir / "sample_galaxies.png", dpi=160, facecolor="#0b1020")
        plt.close(fig)

        with open(output_dir / "metadata_samples.json", "w") as out_f:
            json.dump(app_samples_meta, out_f, indent=2)

    print(f"Exploration complete. Saved artifacts to {output_dir}/")
    print(f"  - Total images: {total_images}")
    print(f"  - HDF5 keys: {keys}")
    print(f"  - Imbalance ratio (max/min): {summary['imbalance_ratio_max_min']}x")
    return summary


def _plot_class_distribution(class_dist: list[dict], total_images: int, out_path: Path) -> None:
    names = [f"{d['class_id']}: {d['short_name']}" for d in class_dist]
    counts = [d["count"] for d in class_dist]
    pcts = [d["percentage"] for d in class_dist]
    colors = [GALAXY_CLASSES[d["class_id"]].color_hex for d in class_dist]

    fig, ax = plt.subplots(figsize=(11, 5.8), facecolor="#0b1020")
    ax.set_facecolor("#111827")
    y = np.arange(len(names))[::-1]
    bars = ax.barh(y, counts, color=colors, edgecolor="#e2e8f0", linewidth=0.4, height=0.72)

    ax.set_yticks(y)
    ax.set_yticklabels(names, color="#f1f5f9", fontsize=10, fontweight="medium")
    ax.set_xlabel("Number of Galaxies", color="#e2e8f0", fontsize=11)
    ax.set_title(
        f"Galaxy10 DECaLS Class Distribution (Total = {total_images:,} galaxies)",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.tick_params(axis="x", colors="#cbd5e1")
    ax.grid(axis="x", color="#334155", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(counts) * 1.2)

    for bar, count, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_width() + max(counts) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            color="#f8fafc",
            fontsize=9.5,
            fontweight="bold",
        )

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#475569")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#0b1020")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Explore Galaxy10 DECaLS HDF5 dataset.")
    parser.add_argument("--h5", type=Path, default=DEFAULT_H5)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    inspect_h5_and_export(args.h5, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
