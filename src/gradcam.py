"""Grad-CAM heatmaps and spatial region analysis for galaxy predictions."""

import matplotlib
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.metadata import GALAXY_CLASSES
from src.models import get_gradcam_target_layer


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._fwd = target_layer.register_forward_hook(self._on_forward)
        self._bwd = target_layer.register_full_backward_hook(self._on_backward)

    def _on_forward(self, module, inp, out):
        self.activations = out.detach()

    def _on_backward(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def remove_hooks(self):
        self._fwd.remove()
        self._bwd.remove()

    def generate(self, input_tensor, target_class=None):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
        if target_class is None:
            target_class = int(probs.argmax())

        logits[0, target_class].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)

        heatmap = cam[0, 0].cpu().numpy()
        lo, hi = float(heatmap.min()), float(heatmap.max())
        if hi - lo > 1e-8:
            heatmap = (heatmap - lo) / (hi - lo)
        else:
            heatmap = np.zeros_like(heatmap)

        return heatmap, target_class, probs


def overlay_heatmap(rgb_image, heatmap, alpha=0.45, colormap_name="inferno"):
    h, w = rgb_image.shape[:2]
    if heatmap.shape != (h, w):
        resized = Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
        heatmap = np.asarray(resized, dtype=np.float32) / 255.0

    cmap = matplotlib.colormaps[colormap_name]
    colored = (cmap(np.clip(heatmap, 0.0, 1.0))[..., :3] * 255.0).astype(np.uint8)

    # Blend proportional to heatmap intensity so background sky stays clean
    weight = (alpha * np.clip(heatmap, 0.0, 1.0))[..., None]
    blended = np.clip(rgb_image.astype(np.float32) * (1.0 - weight) + colored.astype(np.float32) * weight, 0, 255)
    return colored, blended.astype(np.uint8)


def analyze_attention_region(heatmap, predicted_class, confidence):
    h, w = heatmap.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    radius = np.sqrt(((yy - cy) / (h / 2.0)) ** 2 + ((xx - cx) / (w / 2.0)) ** 2)

    hot = heatmap >= 0.55
    if hot.sum() < 10:
        hot = heatmap >= np.percentile(heatmap, 90)

    weights = np.where(hot, heatmap, 0.0)
    total_w = float(weights.sum()) + 1e-8

    core_share = float((weights * (radius <= 0.35)).sum() / total_w)
    mid_share = float((weights * ((radius > 0.35) & (radius <= 0.70))).sum() / total_w)
    outer_share = float((weights * (radius > 0.70)).sum() / total_w)
    coverage_pct = float(100.0 * hot.mean())

    ys, xs = np.where(hot)
    if len(ys) > 5:
        coords = np.column_stack([xs - xs.mean(), ys - ys.mean()]).astype(np.float64)
        eigvals = np.linalg.eigvalsh(np.cov(coords.T))
        elongation = float(np.sqrt(max(eigvals[-1], 1e-6) / max(eigvals[0], 1e-6)))
    else:
        elongation = 1.0

    if core_share >= 0.55:
        focus_zone = "central core / bulge"
    elif outer_share >= 0.45:
        focus_zone = "outer envelope / extended arms or halo"
    elif mid_share >= 0.50:
        focus_zone = "mid-disk region (spiral arms / bar junction)"
    else:
        focus_zone = "across both the central core and outer disk structure"

    if elongation >= 2.0:
        shape_phrase = "strongly elongated, linear attention footprint"
    elif elongation >= 1.35:
        shape_phrase = "moderately oval attention footprint"
    else:
        shape_phrase = "compact, roughly circular attention footprint"

    info = GALAXY_CLASSES[predicted_class]
    conf_word = "high" if confidence >= 0.75 else ("moderate" if confidence >= 0.45 else "low (borderline)")

    explanation = (
        f"The model classified this galaxy as **{info.name}** ({info.hubble_type}) with "
        f"**{conf_word} confidence ({confidence * 100:.1f}%)**. "
        f"Its Grad-CAM activation concentrates primarily on the **{focus_zone}** "
        f"({coverage_pct:.1f}% of the image above the high-attention threshold), showing a "
        f"**{shape_phrase}**. For this class, the network typically detects {info.what_model_looks_for}."
    )

    return {
        "focus_zone": focus_zone,
        "shape_phrase": shape_phrase,
        "coverage_pct": f"{coverage_pct:.1f}%",
        "core_share": f"{core_share * 100:.0f}%",
        "mid_share": f"{mid_share * 100:.0f}%",
        "outer_share": f"{outer_share * 100:.0f}%",
        "explanation": explanation,
    }


def explain_prediction(model, model_name, input_tensor, original_rgb_224, target_class=None, alpha=0.48):
    layer = get_gradcam_target_layer(model, model_name)
    cam = GradCAM(model, layer)
    try:
        heatmap, used_class, probs = cam.generate(input_tensor, target_class=target_class)
    finally:
        cam.remove_hooks()

    colored, blended = overlay_heatmap(original_rgb_224, heatmap, alpha=alpha)
    spatial = analyze_attention_region(heatmap, used_class, float(probs[used_class]))
    top_indices = np.argsort(probs)[::-1]

    return {
        "predicted_class": int(top_indices[0]),
        "target_class_explained": int(used_class),
        "probabilities": probs,
        "top_indices": [int(i) for i in top_indices],
        "heatmap": heatmap,
        "heatmap_rgb": colored,
        "overlay_rgb": blended,
        "spatial": spatial,
    }
