"""Download and verify the Galaxy10 DECaLS HDF5 dataset."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import requests
from tqdm import tqdm

ZENODO_URL = "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5?download=1"
DEFAULT_OUTPUT = Path("data/Galaxy10_DECals.h5")


def verify_h5(path):
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        if "images" not in f or "ans" not in f:
            raise ValueError(f"Expected 'images' and 'ans' in HDF5 file, got: {keys}")

        datasets = {
            k: {"shape": list(f[k].shape), "dtype": str(f[k].dtype)}
            for k in keys
        }
        labels = np.asarray(f["ans"])
        unique, counts = np.unique(labels, return_counts=True)

        return {
            "path": str(path),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "keys": keys,
            "datasets": datasets,
            "class_counts": {int(u): int(c) for u, c in zip(unique, counts)},
        }


def download_dataset(output_path=DEFAULT_OUTPUT, url=ZENODO_URL):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = output_path.with_suffix(".h5.part")

    if output_path.exists():
        try:
            info = verify_h5(output_path)
            print(f"Found verified dataset at {output_path} ({info['size_mb']} MB)")
            return output_path
        except Exception as err:
            print(f"Existing file failed check ({err}), re-downloading...")
            output_path.unlink(missing_ok=True)

    # Resume partial download if interrupted
    downloaded = part_path.stat().st_size if part_path.exists() else 0
    headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}

    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        if resp.status_code != 416:
            resp.raise_for_status()
            mode = "ab" if resp.status_code == 206 else "wb"
            if mode == "wb":
                downloaded = 0

            total = int(resp.headers.get("content-length", 0)) + downloaded
            with open(part_path, mode) as out, tqdm(
                total=total if total > 0 else None,
                initial=downloaded,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="Downloading Galaxy10_DECals.h5",
            ) as bar:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        out.write(chunk)
                        bar.update(len(chunk))

    part_path.rename(output_path)
    info = verify_h5(output_path)
    print(f"\nVerified {output_path} ({info['size_mb']} MB)")
    for name, meta in info["datasets"].items():
        print(f"  {name}: shape={meta['shape']}, dtype={meta['dtype']}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Download Galaxy10 DECaLS HDF5 dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--url", type=str, default=ZENODO_URL)
    args = parser.parse_args()
    download_dataset(args.output, args.url)


if __name__ == "__main__":
    main()
