# Galaxy10 DECaLS Dataset

- **Source:** [Zenodo Record 10845026](https://zenodo.org/records/10845026) (DESI Legacy Imaging Surveys + Galaxy Zoo classifications)
- **Main file:** `data/Galaxy10_DECals.h5` (~2.6 GB, excluded from Git via `.gitignore`)
- **Total images:** 17,736 colored galaxy cutouts (`256 × 256 × 3`, `uint8`)
- **Number of classes:** 10 morphological categories

## HDF5 Keys Verified

| Key | Shape | Dtype | Notes |
|---|---|---|---|
| `images` | `(17736, 256, 256, 3)` | `uint8` | RGB galaxy cutouts (range 0–255) |
| `ans` | `(17736,)` | `uint8` | Class labels `0`–`9` (0 missing) |
| `ra` | `(17736,)` | `float64` | Right ascension in degrees |
| `dec` | `(17736,)` | `float64` | Declination in degrees |
| `redshift` | `(17736,)` | `float64` | Spectroscopic redshift (**92 NaN values**) |
| `pxscale` | `(17736,)` | `float64` | Pixel scale in arcsec/pixel |

## Download & Preprocess

```bash
python -m src.download_data
python -m src.explore
python -m src.dataset
```
