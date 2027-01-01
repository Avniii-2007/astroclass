# AstroClass — AI-Powered Galaxy Classification System

Deep-learning pipeline and interactive Streamlit web application for classifying galaxy morphology using **Galaxy10 DECaLS** (DESI Legacy Imaging Surveys + Galaxy Zoo).

- **Project Status:** Completed (v1 — Sections 1–13 implemented and verified; Section 14 reserved for future scope)
- **Dataset:** [Galaxy10 DECaLS on Zenodo](https://zenodo.org/records/10845026) (17,736 images, 10 classes, `256 × 256 × 3` HDF5)
- **Framework:** PyTorch, Torchvision, Scikit-learn, H5Py, Streamlit, Plotly, Matplotlib, Seaborn

---

## Key Test-Set Results (`n = 2,661` held-out galaxies)

| Model | Params | Test Accuracy | Top-3 Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Basic CNN (From Scratch)** | 423,082 | 55.17% | 85.12% | 55.69% | 51.07% | 51.40% | 53.87% |
| **ResNet18 (Transfer Learning)** | 11,181,642 | **82.71%** | **97.52%** | **80.91%** | **82.56%** | **81.47%** | **82.97%** |

*Note: Existing saved checkpoints were trained with `AdamW`, `batch_size=64`, sqrt-dampened class weights, horizontal/vertical flips, and 360° rotation (`cnn`: 12 epochs, best epoch 10; `resnet18`: 2 warmup + 6 fine-tune epochs, best epoch 8). Both `src/dataset.py` and `src/train.py` also now include small-scale zoom/shift affine augmentation (`scale 0.92–1.08`, `translate ±4%`) for future retraining.*

---

## Project Folder Structure

```text
astroclass project/
├── app.py                        # Primary Streamlit web app
├── app/
│   ├── app.py                    # Alternate entrypoint (`streamlit run app/app.py`)
│   └── utils.py                  # Inference, Grad-CAM & optional OpenCV CLAHE helpers
├── dataset/
│   └── README.md                 # Galaxy10 DECaLS schema & download instructions
├── data/                         # Local HDF5 & cached 224x224 arrays (git-ignored)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_cnn_model.ipynb
│   ├── 04_resnet18_model.ipynb
│   └── 05_model_evaluation.ipynb
├── models/
│   ├── cnn_model.py              # BasicCNN wrapper module
│   ├── resnet_model.py           # ResNet18 wrapper module
│   ├── gradcam.py                # Grad-CAM wrapper module
│   ├── cnn_best.pt               # Saved BasicCNN checkpoint (git-ignored)
│   └── resnet18_best.pt          # Saved ResNet18 checkpoint (git-ignored)
├── saved_models/
│   └── README.md                 # Checkpoint metrics & reproduction guide
├── src/
│   ├── metadata.py               # 10-class morphology definitions & cues
│   ├── download_data.py          # Download & verify Galaxy10_DECals.h5
│   ├── explore.py                # EDA, HDF5 inspection & sample export
│   ├── dataset.py                # 224x224 cache, normalization, augmentation & splits
│   ├── models.py                 # BasicCNN & pretrained ResNet18 definitions
│   ├── train.py                  # GPU-batched training loop & curves
│   ├── evaluate.py               # Metrics, confusion matrices & error analysis
│   └── gradcam.py                # Grad-CAM saliency maps & region explanations
├── results/
│   ├── plots/                    # Distribution, sample grid, curves, confusion matrices
│   └── evaluation/               # HDF5, split, history, and test-set JSON reports
├── outputs/                      # Runtime artifacts read by the Streamlit app
├── .streamlit/config.toml        # Dark cosmic theme
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quick Start

```bash
source .venv/bin/activate

# 1. Download & explore Galaxy10 DECaLS
python -m src.download_data
python -m src.explore

# 2. Preprocess (224x224 cache + stratified 70/15/15 split)
python -m src.dataset

# 3. Train both models
python -m src.train --model both --epochs-cnn 12 --epochs-resnet 8 --warmup-resnet 2 --batch-size 64

# 4. Evaluate & compare on the held-out test set
python -m src.evaluate --model both --batch-size 64

# 5. Launch the Streamlit application (either command works)
streamlit run app.py
# or:
streamlit run app/app.py
```

## Web App Features
1. **Galaxy Image Upload** (PNG/JPG/JPEG/WEBP) or curated Galaxy10 DECaLS sample picker with real metadata (`RA`, `Dec`, `redshift`, `pxscale`).
2. **Galaxy Classification** with ResNet18, Basic CNN, or side-by-side **Compare Both Models**.
3. **Prediction Confidence** & interactive Plotly chart across all 10 classes.
4. **Top-3 Predictions** highlighted with Hubble type badges and probability bars.
5. **Grad-CAM Visualisation** (input / heatmap / overlay) with configurable opacity, target class selector, region shares, and plain-English explanation.
6. **Galaxy Information** (descriptions, key features, astrophysical notes, common confusions).
7. **Model Information & Dataset Explorer Tabs** (test-set metrics, curves, confusion matrices, hardest classes, HDF5 schema, class distribution, sample gallery).

*Disclaimer: Confidence scores represent model probabilities, not guaranteed scientific certainty.*

## Future Scope
- Larger astronomical datasets and additional catalogues
- Advanced backbones such as EfficientNet or Vision Transformers
- Fusing astronomical metadata (`redshift`, `pxscale`) with image features
- Galaxy similarity search and morphology-vs-redshift trend analysis

## References
- [Galaxy10 DECaLS (Zenodo)](https://zenodo.org/records/10845026)
- [astroNN / Galaxy10 Documentation](https://github.com/henrysky/astroNN)
- [PyTorch](https://pytorch.org/) · [Torchvision](https://pytorch.org/vision/) · [Scikit-learn](https://scikit-learn.org/)
- [Galaxy Zoo](https://www.zooniverse.org/projects/zookeeper/galaxy-zoo) · [NASA Open Data](https://data.nasa.gov/) · [NASA ADS](https://ui.adsabs.harvard.edu/)
- [Streamlit](https://streamlit.io/)
