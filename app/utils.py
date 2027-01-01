"""Helper utilities for the AstroClass Streamlit application."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch

from src.dataset import IMG_SIZE, get_transforms
from src.gradcam import explain_prediction
from src.metadata import GALAXY_CLASSES
from src.models import get_device, load_trained_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RESULTS_DIR = PROJECT_ROOT / "results"


def load_json(path: Path) -> Optional[dict | list]:
    """Safely load a JSON file if it exists."""
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


def preprocess_uploaded_image(image: Image.Image) -> tuple[torch.Tensor, np.ndarray]:
    """Resize an uploaded PIL image to 224x224 RGB and normalize for inference."""
    rgb = image.convert("RGB")
    resized_pil = rgb.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    rgb_224 = np.asarray(resized_pil, dtype=np.uint8)
    tf = get_transforms(IMG_SIZE)["test"]
    tensor = tf(rgb).unsqueeze(0).to(get_device())
    return tensor, rgb_224


def enhance_contrast_preview(rgb_image: np.ndarray) -> np.ndarray:
    """Optionally enhance faint outer galaxy structures using CLAHE (OpenCV) if installed."""
    try:
        import cv2

        lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_ch)
        merged = cv2.merge((l_enhanced, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    except ImportError:
        return rgb_image


def predict_with_gradcam(
    model_name: str,
    image: Image.Image,
    target_class: int | None = None,
    alpha: float = 0.48,
) -> dict:
    """Run inference and Grad-CAM explainability using a saved checkpoint."""
    ckpt_path = MODELS_DIR / f"{model_name}_best.pt"
    model, ckpt = load_trained_model(model_name, ckpt_path, device=get_device())
    tensor, rgb_224 = preprocess_uploaded_image(image)
    result = explain_prediction(
        model=model,
        model_name=model_name,
        input_tensor=tensor,
        original_rgb_224=rgb_224,
        target_class=target_class,
        alpha=alpha,
    )
    result["model_display_name"] = ckpt.get("display_name", model_name.upper())
    result["predicted_info"] = GALAXY_CLASSES[result["predicted_class"]]
    return result
