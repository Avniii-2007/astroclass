"""AstroClass Streamlit application."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import streamlit as st

from app.utils import enhance_contrast_preview
from src.dataset import IMG_SIZE, get_transforms
from src.gradcam import explain_prediction
from src.metadata import GALAXY_CLASSES, NUM_CLASSES
from src.models import get_device, load_trained_model

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
PLOTS_DIR = ROOT / "results" / "plots"
STYLES_PATH = ROOT / "app" / "styles.css"

MODEL_LABELS = {
    "resnet18": "ResNet18 (Transfer Learning)",
    "cnn": "Basic CNN (From Scratch)",
}

st.set_page_config(
    page_title="AstroClass — Galaxy Morphology Observatory",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_styles():
    if STYLES_PATH.exists():
        st.markdown(f"<style>{STYLES_PATH.read_text()}</style>", unsafe_allow_html=True)


def kpi_card(label, value, delta="", delta_kind="neu", accent="#8b5cf6"):
    delta_html = f'<span class="kpi-delta delta-{delta_kind}">{delta}</span>' if delta else ""
    return (
        f'<div class="kpi-card" style="--accent:{accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{delta_html}"
        f"</div>"
    )


def get_plot_path(filename):
    path = PLOTS_DIR / filename
    return path if path.exists() else OUTPUTS_DIR / filename


@st.cache_resource
def load_cached_model(model_name):
    ckpt_path = MODELS_DIR / f"{model_name}_best.pt"
    if not ckpt_path.exists():
        return None, {}
    return load_trained_model(model_name, ckpt_path, device=get_device())


def load_json(path):
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


def preprocess_pil(image):
    rgb = image.convert("RGB")
    rgb_224 = np.asarray(rgb.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
    tensor = get_transforms(IMG_SIZE)["test"](rgb).unsqueeze(0).to(get_device())
    return tensor, rgb_224


def make_probability_chart(probs, title="All 10-Class Probabilities"):
    order = np.argsort(probs)
    top_id = int(order[-1])
    labels = [f"{int(i)}: {GALAXY_CLASSES[int(i)].short_name}" for i in order]
    values = [float(probs[int(i)] * 100.0) for i in order]
    colors = [
        GALAXY_CLASSES[int(i)].color_hex if int(i) == top_id else "rgba(100, 116, 139, 0.45)"
        for i in order
    ]
    borders = ["#f8fafc" if int(i) == top_id else "rgba(148, 163, 184, 0.3)" for i in order]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color=borders, width=1.1)),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(color="#f1f5f9", size=11),
            hovertemplate="<b>%{y}</b><br>Probability: %{x:.2f}%<extra></extra>",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#f8fafc"), x=0.02),
        xaxis=dict(
            title=dict(text="Model Probability (%)", font=dict(color="#cbd5e1", size=12)),
            range=[0, max(max(values) * 1.22, 28)],
            gridcolor="rgba(51, 65, 85, 0.45)",
            color="#94a3b8",
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text="Galaxy Morphology Class", font=dict(color="#cbd5e1", size=12)),
            color="#e2e8f0",
            tickfont=dict(size=11.5),
        ),
        paper_bgcolor="rgba(12, 19, 36, 0.85)",
        plot_bgcolor="rgba(12, 19, 36, 0.0)",
        height=390,
        margin=dict(l=12, r=48, t=44, b=46),
    )
    return fig


def make_attention_share_chart(core_pct, mid_pct, outer_pct):
    fig = go.Figure()
    segments = [
        ("Core / Bulge", core_pct, "#c084fc"),
        ("Mid-Disk (Arms / Bar)", mid_pct, "#22d3ee"),
        ("Outer Envelope / Halo", outer_pct, "#34d399"),
    ]
    for name, val, color in segments:
        fig.add_trace(
            go.Bar(
                name=name,
                x=[val],
                y=["Attention"],
                orientation="h",
                marker=dict(color=color, line=dict(color="#060913", width=1.5)),
                text=[f"{val:.0f}%" if val >= 9 else ""],
                textposition="inside",
                textfont=dict(color="#060913", size=11, family="Inter"),
                hovertemplate=f"<b>{name}</b>: {val:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="stack",
        xaxis=dict(
            title=dict(text="Share of Model Attention (%)", font=dict(color="#94a3b8", size=11)),
            range=[0, 100],
            tickvals=[0, 25, 50, 75, 100],
            ticktext=["0%", "25%", "50%", "75%", "100%"],
            color="#94a3b8",
            gridcolor="rgba(51, 65, 85, 0.35)",
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text="Region", font=dict(color="#94a3b8", size=11)),
            showticklabels=False,
            showgrid=False,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=128,
        margin=dict(l=12, r=8, t=8, b=58),
        legend=dict(orientation="h", yanchor="top", y=1.35, xanchor="center", x=0.5, font=dict(color="#cbd5e1", size=11)),
    )
    return fig


def render_top3_cards(probs):
    top3 = np.argsort(probs)[::-1][:3]
    rank_labels = ["#1 TOP MATCH", "#2 RUNNER-UP", "#3 CANDIDATE"]
    for rank, cid in enumerate(top3):
        cid = int(cid)
        info = GALAXY_CLASSES[cid]
        pct = float(probs[cid] * 100.0)
        is_top = rank == 0
        card_cls = "pred-card pred-card-top" if is_top else "pred-card"
        bar_grad = f"linear-gradient(90deg, {info.color_hex} 0%, #c084fc 100%)" if is_top else info.color_hex
        st.markdown(
            f"""
            <div class="{card_cls}">
                <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:0.5rem;">
                    <div>
                        <div style="font-size:0.68rem; font-weight:700; letter-spacing:0.08em; color:{'#c4b5fd' if is_top else '#94a3b8'}; margin-bottom:0.2rem;">
                            {rank_labels[rank]}
                        </div>
                        <div style="font-weight:700; color:#f8fafc; font-size:{'1.1rem' if is_top else '0.96rem'};">
                            <span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{info.color_hex};margin-right:0.42rem;"></span>
                            {info.name}
                        </div>
                    </div>
                    <div style="font-weight:800; color:{info.color_hex}; font-size:{'1.32rem' if is_top else '1.08rem'};">
                        {pct:.1f}%
                    </div>
                </div>
                <div style="margin-top:0.38rem;">
                    <span class="badge">Class {cid}</span>
                    <span class="badge">{info.hubble_type}</span>
                </div>
                <div class="pred-bar-bg">
                    <div class="pred-bar-fill" style="width:{min(max(pct, 1.0), 100.0):.1f}%; background:{bar_grad};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_single_model_analysis(model_key, image, sample_meta, cam_alpha, cam_target_choice, show_clahe):
    model, ckpt = load_cached_model(model_key)
    if model is None:
        st.warning(f"Checkpoint `models/{model_key}_best.pt` not found. Train with `python -m src.train`.")
        return

    tensor, rgb_224 = preprocess_pil(image)
    target_class = None if cam_target_choice == "Predicted Class (Top-1)" else int(cam_target_choice.split(":")[0])

    result = explain_prediction(
        model=model,
        model_name=model_key,
        input_tensor=tensor,
        original_rgb_224=rgb_224,
        target_class=target_class,
        alpha=cam_alpha,
    )

    probs = result["probabilities"]
    pred_id = result["predicted_class"]
    explained_id = result["target_class_explained"]
    pred_info = GALAXY_CLASSES[pred_id]
    conf_pct = float(probs[pred_id] * 100.0)
    top2 = int(result["top_indices"][1])
    margin = (probs[pred_id] - probs[top2]) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi_card("Predicted Class", pred_info.short_name, f"Class {pred_id} • Best matching shape", "neu", pred_info.color_hex), unsafe_allow_html=True)
    k2.markdown(kpi_card("Model Confidence", f"{conf_pct:.1f}%", f"+{margin:.1f}% ahead of 2nd guess", "pos" if conf_pct >= 65 else "neu", "#22d3ee"), unsafe_allow_html=True)
    k3.markdown(kpi_card("Hubble Type", pred_info.hubble_type, "Standard astronomy shape code", "neu", "#818cf8"), unsafe_allow_html=True)
    if sample_meta and sample_meta.get("true_class") is not None:
        is_match = pred_id == sample_meta["true_class"]
        k4.markdown(
            kpi_card(
                "Ground Truth",
                sample_meta["short_name"],
                "✓ Matches human label" if is_match else "✗ Differs from human label",
                "pos" if is_match else "neg",
                "#34d399" if is_match else "#fb7185",
            ),
            unsafe_allow_html=True,
        )
    else:
        k4.markdown(kpi_card("2nd Best Guess", GALAXY_CLASSES[top2].short_name, f"{probs[top2]*100:.1f}% probability", "neu", "#c084fc"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.0, 1.32], gap="large")
    with left_col:
        st.markdown("<div class='section-title'>🏆 Top 3 Predicted Classes</div>", unsafe_allow_html=True)
        st.caption("The 3 galaxy shapes the AI thinks are most likely. Higher % = stronger visual match.")
        render_top3_cards(probs)
    with right_col:
        st.markdown("<div class='section-title'>📊 Probability Distribution</div>", unsafe_allow_html=True)
        st.caption("Every bar shows the AI's confidence for one of the 10 galaxy types (all 10 add up to 100%).")
        st.plotly_chart(
            make_probability_chart(probs, title=f"{ckpt.get('display_name', model_key.upper())} — All 10 Classes"),
            width="stretch",
        )

    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='section-title'>🔥 Grad-CAM Attention Map — Explaining Class {explained_id}: {GALAXY_CLASSES[explained_id].name}</div>",
        unsafe_allow_html=True,
    )

    if show_clahe:
        g1, g2, g3, g4 = st.columns(4)
        g1.image(rgb_224, caption="Input (224 × 224)", width="stretch")
        g2.image(enhance_contrast_preview(rgb_224), caption="Enhanced Preview (CLAHE)", width="stretch")
        g3.image(result["heatmap_rgb"], caption="Grad-CAM Saliency", width="stretch")
        g4.image(result["overlay_rgb"], caption="Attention Overlay", width="stretch")
    else:
        g1, g2, g3 = st.columns(3)
        g1.image(rgb_224, caption="Input Image (224 × 224)", width="stretch")
        g2.image(result["heatmap_rgb"], caption="Grad-CAM Saliency Heatmap", width="stretch")
        g3.image(result["overlay_rgb"], caption="Attention Overlay (Warm = Higher Influence)", width="stretch")

    sp = result["spatial"]
    st.markdown(
        """
        <div class="cam-legend">
            <b>How to read Grad-CAM:</b>
            <span><span class="cam-dot" style="background:#0f172a;border:1px solid #475569;"></span>Dark = Ignored sky</span>
            <span><span class="cam-dot" style="background:#9333ea;"></span>Purple/Pink = Mild clue</span>
            <span><span class="cam-dot" style="background:#fb923c;"></span>Orange = Strong clue</span>
            <span><span class="cam-dot" style="background:#fef08a;"></span>Bright Yellow = Main reason for prediction</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f"<div class='explain-box'>{sp['explanation']}</div>", unsafe_allow_html=True)

    core_v = float(sp["core_share"].rstrip("%"))
    mid_v = float(sp["mid_share"].rstrip("%"))
    outer_v = float(sp["outer_share"].rstrip("%"))
    st.caption(
        "**Where the AI focused:** **Core / Bulge** = bright center of the galaxy · "
        "**Mid-Disk** = spiral arms or central bar · **Outer Envelope** = faint outer halo or tidal tails."
    )
    st.plotly_chart(make_attention_share_chart(core_v, mid_v, outer_v), width="stretch")

    st.markdown(
        "<div class='disclaimer-pill'>⚠️ <b>Scientific Note:</b> Confidence scores represent model probabilities, "
        "not guaranteed scientific certainty. Faint arms, foreground stars, or borderline mergers can shift predictions.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    info_col, meta_col = st.columns([1.35, 1.0], gap="large")
    with info_col:
        chips = "".join(f'<span class="feat-chip">✦ {f}</span>' for f in pred_info.key_features)
        st.markdown(
            f"""
            <div class="morph-card" style="--c:{pred_info.color_hex};">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;">
                    <span style="font-size:1.12rem;font-weight:700;color:#f8fafc;">{pred_info.name}</span>
                    <span class="badge">{pred_info.hubble_type}</span>
                </div>
                <p style="color:#cbd5e1;font-size:0.93rem;line-height:1.55;margin:0 0 0.65rem 0;">{pred_info.description}</p>
                <div style="margin-bottom:0.65rem;">{chips}</div>
                <p style="color:#cbd5e1;font-size:0.86rem;margin:0.35rem 0;"><b style="color:#e2e8f0;">Astrophysics:</b> {pred_info.astrophysical_notes}</p>
                <p style="color:#94a3b8;font-size:0.84rem;margin:0.35rem 0 0 0;"><b style="color:#cbd5e1;">Common Ambiguities:</b> {pred_info.common_confusions}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with meta_col:
        st.markdown("<div class='section-title'>🛰️ Image & Dataset Metadata</div>", unsafe_allow_html=True)
        if sample_meta:
            rows = [
                ("Source", "Galaxy10 DECaLS (HDF5)", "Official sky survey dataset"),
                ("Dataset Index", f"#{sample_meta.get('dataset_index')}", "ID number inside the dataset"),
                ("True Label", f"{sample_meta.get('true_class')}: {sample_meta.get('true_name')}", "Human-verified Galaxy Zoo class"),
                ("Hubble Type", sample_meta.get("hubble_type"), "Astronomy morphology code (E/S/SB)"),
                ("Right Ascension (RA)", f"{sample_meta['ra']:.5f}°" if sample_meta.get("ra") is not None else "N/A", "Sky longitude (east–west position)"),
                ("Declination (Dec)", f"{sample_meta['dec']:.5f}°" if sample_meta.get("dec") is not None else "N/A", "Sky latitude (north–south position)"),
                ("Redshift (z)", f"{sample_meta['redshift']:.5f}" if sample_meta.get("redshift") is not None else "N/A", "Light stretching; higher = farther away"),
                ("Pixel Scale", f"{sample_meta['pxscale']:.4f} arcsec/px" if sample_meta.get("pxscale") is not None else "N/A", "Sky angle covered by 1 pixel"),
            ]
        else:
            w, h = image.size
            rows = [
                ("Source", "User Uploaded Image", "Your uploaded astronomical image"),
                ("Original Size", f"{w} × {h} px", "Width × height before resizing"),
                ("Color Mode", image.mode, "Converted to RGB for the AI"),
                ("Model Input", f"{IMG_SIZE} × {IMG_SIZE} px", "Standard size expected by ResNet18/CNN"),
                ("Normalization", "ImageNet mean / std", "Scales pixel brightness consistently"),
                ("Catalog Metadata", "N/A for custom uploads", "Pick a Galaxy10 sample to see RA/Dec/z"),
            ]
        st.dataframe(pd.DataFrame(rows, columns=["Property", "Value", "What It Means"]), hide_index=True, width="stretch")


def render_hero(eval_res):
    res_acc = f"{eval_res['accuracy']*100:.1f}%" if eval_res else "—"
    res_top3 = f"{eval_res['top3_accuracy']*100:.1f}%" if eval_res else "—"
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-eyebrow">DESI Legacy Surveys &bull; Galaxy Zoo &bull; PyTorch</div>
            <h1 class="hero-title">🌌 AstroClass Galaxy Observatory</h1>
            <p class="hero-sub">
                AI-powered morphological classification across 10 galaxy types with transfer learning,
                calibrated confidence breakdowns, and Grad-CAM visual explainability.
            </p>
            <div class="pill-row">
                <span class="hero-pill">🛰️ Galaxy10 DECaLS &bull; 17,736 Images</span>
                <span class="hero-pill pill-accent">✓ ResNet18 &bull; {res_acc} Test Acc</span>
                <span class="hero-pill">🎯 Top-3 &bull; {res_top3}</span>
                <span class="hero-pill">🔥 Grad-CAM Explainable AI</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_quick_guide():
    s1, s2, s3 = st.columns(3)
    steps = [
        ("1", "Choose or Upload a Galaxy", "Pick a real Galaxy10 DECaLS cutout with survey metadata, or upload your own PNG/JPG/WEBP galaxy image."),
        ("2", "Pick an AI Model (Sidebar)", "Run <b>ResNet18</b> (recommended, 82.7% acc), <b>Basic CNN</b>, or <b>Compare Both Models</b> side-by-side."),
        ("3", "Inspect Predictions &amp; Grad-CAM", "View the Top-3 classes, 10-class confidence chart, Grad-CAM heatmaps, and plain-English explanations."),
    ]
    for col, (num, title, desc) in zip((s1, s2, s3), steps):
        col.markdown(
            f'<div class="step-card"><div><span class="step-num">{num}</span><span class="step-title">{title}</span></div><div class="step-desc">{desc}</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)


def render_sidebar(available_models, eval_res, eval_cnn):
    st.sidebar.markdown(
        '<div class="sidebar-brand"><div style="font-size:1.05rem;font-weight:800;color:#f8fafc;">🌌 AstroClass Controls</div>'
        '<div style="font-size:0.78rem;color:#94a3b8;margin-top:0.15rem;">Deep-Learning Morphology Analyzer</div></div>',
        unsafe_allow_html=True,
    )
    mode_options = [MODEL_LABELS[m] for m in available_models]
    if len(available_models) == 2:
        mode_options.append("Compare Both Models")

    selected_mode = st.sidebar.radio(
        "Model Selection",
        mode_options,
        index=0,
        help="ResNet18 (82.7% test accuracy) is recommended. Basic CNN (55.2%) is a simpler baseline. Choose 'Compare Both Models' to view them side-by-side.",
    )
    cam_alpha = st.sidebar.slider(
        "Grad-CAM Overlay Strength",
        0.15,
        0.85,
        0.50,
        0.05,
        help="Controls how strongly the attention heatmap is blended over the galaxy image.",
    )
    target_options = ["Predicted Class (Top-1)"] + [f"{i}: {GALAXY_CLASSES[i].short_name}" for i in range(NUM_CLASSES)]
    cam_target_choice = st.sidebar.selectbox(
        "Grad-CAM Target Class",
        target_options,
        index=0,
        help="Default explains the #1 predicted class. Pick any other class to see which regions support it.",
    )
    show_clahe = st.sidebar.toggle(
        "Contrast Preview (CLAHE)",
        value=False,
        help="Enhances faint outer spiral arms and tidal tails for visual inspection (does not alter model predictions).",
    )

    if eval_res and eval_cnn:
        st.sidebar.markdown("---")
        st.sidebar.markdown("**Quick Benchmark (`n=2,661`)**")
        st.sidebar.caption(
            f"• **ResNet18:** `{eval_res['accuracy']*100:.2f}%` acc · `{eval_res['macro_f1']*100:.2f}%` F1\n"
            f"• **Basic CNN:** `{eval_cnn['accuracy']*100:.2f}%` acc · `{eval_cnn['macro_f1']*100:.2f}%` F1"
        )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Compute Device:** `{get_device()}`\n\n**Input Size:** `224 × 224` RGB\n\n"
        "*Confidence scores represent model probabilities, not guaranteed scientific certainty.*"
    )
    return selected_mode, cam_alpha, cam_target_choice, show_clahe


def render_classify_tab(selected_mode, cam_alpha, cam_target_choice, show_clahe):
    st.caption(
        "Upload any galaxy image or pick a real survey cutout below to see its predicted morphological type, "
        "Top-3 probabilities, Grad-CAM visual explanation, and astrophysical details."
    )
    input_mode = st.radio("Choose Image Source", ["Upload a Galaxy Image", "Pick a Galaxy10 DECaLS Sample"], horizontal=True)

    selected_image = None
    selected_meta = None

    if input_mode == "Upload a Galaxy Image":
        uploaded = st.file_uploader("Upload a galaxy image (PNG, JPG, JPEG, WEBP)", type=["png", "jpg", "jpeg", "webp"])
        if uploaded is not None:
            selected_image = Image.open(uploaded)
            c_img, c_txt = st.columns([0.8, 2.2], gap="large")
            c_img.image(selected_image, caption=uploaded.name, width=230)
            w, h = selected_image.size
            c_txt.markdown(
                f"""
                <div class="morph-card" style="--c:#22d3ee;">
                    <div style="font-weight:700;color:#f8fafc;font-size:1.02rem;">Uploaded Image Ready for Analysis</div>
                    <p style="color:#94a3b8;font-size:0.88rem;margin:0.3rem 0;">Predictions, Top-3 rankings, probability distribution, and Grad-CAM attention maps are rendered below.</p>
                    <div class="meta-strip">
                        <span class="meta-chip"><b>File</b> {uploaded.name}</span>
                        <span class="meta-chip"><b>Dimensions</b> {w} × {h} px</span>
                        <span class="meta-chip"><b>Mode</b> {selected_image.mode}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        samples = load_json(OUTPUTS_DIR / "metadata_samples.json") or []
        if not samples:
            st.warning("No exported sample galaxies found. Run `python -m src.explore` first.")
        else:
            fc1, fc2 = st.columns([1.0, 1.5])
            class_filter = fc1.selectbox(
                "Filter Sample by True Class",
                ["All Classes"] + [f"{i}: {GALAXY_CLASSES[i].name}" for i in range(NUM_CLASSES)],
            )
            filtered = samples if class_filter == "All Classes" else [s for s in samples if s["true_class"] == int(class_filter.split(":")[0])]
            sample_labels = [
                f"#{s['dataset_index']} — {s['short_name']} (Class {s['true_class']})"
                + (f" | z={s['redshift']:.3f}" if s.get("redshift") else "")
                for s in filtered
            ]
            chosen_idx = fc2.selectbox("Select Galaxy Sample", range(len(filtered)), format_func=lambda i: sample_labels[i])
            selected_meta = filtered[chosen_idx]
            sample_path = ROOT / selected_meta["path"]
            if sample_path.exists():
                selected_image = Image.open(sample_path)
                c_img, c_txt = st.columns([0.75, 2.25], gap="large")
                c_img.image(selected_image, width=220)
                z_txt = f"{selected_meta['redshift']:.4f}" if selected_meta.get("redshift") is not None else "N/A"
                ra_txt = f"{selected_meta['ra']:.3f}°" if selected_meta.get("ra") is not None else "N/A"
                dec_txt = f"{selected_meta['dec']:.3f}°" if selected_meta.get("dec") is not None else "N/A"
                px_txt = f"{selected_meta['pxscale']:.3f}\"/px" if selected_meta.get("pxscale") is not None else "N/A"
                true_c = GALAXY_CLASSES[selected_meta["true_class"]].color_hex
                c_txt.markdown(
                    f"""
                    <div class="morph-card" style="--c:{true_c};">
                        <div style="font-size:0.72rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#94a3b8;">Galaxy10 DECaLS Cutout</div>
                        <div style="font-weight:700;color:#f8fafc;font-size:1.12rem;margin:0.2rem 0;">
                            #{selected_meta['dataset_index']} &mdash; {selected_meta['true_name']}
                        </div>
                        <div class="meta-strip">
                            <span class="meta-chip"><b>Hubble</b> {selected_meta['hubble_type']}</span>
                            <span class="meta-chip"><b>RA</b> {ra_txt}</span>
                            <span class="meta-chip"><b>Dec</b> {dec_txt}</span>
                            <span class="meta-chip"><b>Redshift z</b> {z_txt}</span>
                            <span class="meta-chip"><b>Scale</b> {px_txt}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if selected_image is None:
        st.info("Select a Galaxy10 DECaLS sample or upload an astronomical image above to run analysis.")
        return

    st.markdown("---")
    if selected_mode == "Compare Both Models":
        col_a, col_b = st.columns(2, gap="large")
        for col, mkey in [(col_a, "resnet18"), (col_b, "cnn")]:
            with col:
                st.subheader(MODEL_LABELS[mkey])
                render_single_model_analysis(mkey, selected_image, selected_meta, cam_alpha, cam_target_choice, show_clahe)
    else:
        mkey = "resnet18" if "ResNet18" in selected_mode else "cnn"
        render_single_model_analysis(mkey, selected_image, selected_meta, cam_alpha, cam_target_choice, show_clahe)


def render_eval_tab(eval_res, eval_cnn):
    st.caption(
        "Compare the custom Basic CNN baseline against pretrained ResNet18 on 2,661 held-out test galaxies — "
        "including accuracy, F1-scores, learning curves, confusion matrices, and hardest classes."
    )
    if eval_res and eval_cnn:
        acc_gain = (eval_res["accuracy"] - eval_cnn["accuracy"]) * 100
        f1_gain = (eval_res["macro_f1"] - eval_cnn["macro_f1"]) * 100
        e1, e2, e3, e4 = st.columns(4)
        e1.markdown(kpi_card("Winning Model", "ResNet18", "Transfer Learning", "pos", "#8b5cf6"), unsafe_allow_html=True)
        e2.markdown(kpi_card("Test Accuracy", f"{eval_res['accuracy']*100:.2f}%", f"+{acc_gain:.1f} pts vs CNN", "pos", "#34d399"), unsafe_allow_html=True)
        e3.markdown(kpi_card("Top-3 Accuracy", f"{eval_res['top3_accuracy']*100:.2f}%", "n = 2,661 test set", "neu", "#22d3ee"), unsafe_allow_html=True)
        e4.markdown(kpi_card("Macro F1-Score", f"{eval_res['macro_f1']*100:.2f}%", f"+{f1_gain:.1f} pts vs CNN", "pos", "#c084fc"), unsafe_allow_html=True)
        st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    sub_ov, sub_lc, sub_cm, sub_err = st.tabs(
        ["📈 Benchmark Dashboard", "📉 Training Curves", "🧩 Confusion Matrices", "🔍 Hardest Classes"]
    )

    eval_rows = []
    eval_dicts = {}
    for mkey in ("cnn", "resnet18"):
        ev = load_json(OUTPUTS_DIR / f"eval_{mkey}.json")
        hist = load_json(OUTPUTS_DIR / f"history_{mkey}.json")
        if ev:
            eval_dicts[mkey] = ev
            eval_rows.append(
                {
                    "Model": ev["display_name"],
                    "Accuracy (%)": round(ev["accuracy"] * 100, 2),
                    "Top-3 Acc (%)": round(ev["top3_accuracy"] * 100, 2),
                    "Macro Precision (%)": round(ev["macro_precision"] * 100, 2),
                    "Macro Recall (%)": round(ev["macro_recall"] * 100, 2),
                    "Macro F1 (%)": round(ev["macro_f1"] * 100, 2),
                    "Weighted F1 (%)": round(ev["weighted_f1"] * 100, 2),
                    "Best Epoch": ev.get("best_epoch"),
                    "Params": f"{hist['total_params']:,}" if hist else "—",
                }
            )

    with sub_ov:
        comp_img = get_plot_path("model_comparison.png")
        if comp_img.exists():
            st.image(str(comp_img), width="stretch")
        if eval_rows:
            st.dataframe(pd.DataFrame(eval_rows), hide_index=True, width="stretch")
        st.markdown(
            """
            <div class="explain-box" style="margin-top:0.65rem;">
                <b>What these evaluation metrics mean:</b><br/>
                &bull; <b>Accuracy:</b> Percentage of all 2,661 test galaxies classified into the exact right category.<br/>
                &bull; <b>Top-3 Accuracy:</b> Percentage of galaxies where the true class is among the AI's top 3 guesses (<b>97.52%</b> for ResNet18).<br/>
                &bull; <b>Precision:</b> When the AI predicts a class, how often is it actually right?<br/>
                &bull; <b>Recall:</b> Out of all real galaxies of a given shape, how many did the AI successfully find?<br/>
                &bull; <b>Macro F1 vs. Weighted F1:</b> Macro F1 treats all 10 classes equally (even rare ones like Cigar Smooth); Weighted F1 weights by class size.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with sub_lc:
        st.caption(
            "How to read learning curves: **Loss** should steadily fall; **Accuracy / F1** should rise. "
            "When Validation curves track close to Train curves, the model generalizes well without memorizing."
        )
        for mkey, title in (("resnet18", "ResNet18 (Transfer Learning)"), ("cnn", "Basic CNN (From Scratch)")):
            p = get_plot_path(f"curves_{mkey}.png")
            if p.exists():
                st.markdown(f"<div class='section-title'>{title}</div>", unsafe_allow_html=True)
                st.image(str(p), width="stretch")

    with sub_cm:
        st.caption(
            "How to read a confusion matrix: Bright **diagonal squares** are correct predictions. "
            "Off-diagonal squares show which pairs of galaxy shapes look similar and get confused."
        )
        for mkey, title in (("resnet18", "ResNet18 (Transfer Learning)"), ("cnn", "Basic CNN (From Scratch)")):
            p = get_plot_path(f"confusion_matrix_{mkey}.png")
            if p.exists():
                st.markdown(f"<div class='section-title'>{title}</div>", unsafe_allow_html=True)
                st.image(str(p), width="stretch")

    with sub_err:
        st.caption(
            "Sorted from hardest (lowest F1-score) to easiest. Subtle boundaries—like Disturbed vs. Loose Spiral—"
            "are the main source of errors even for human astronomers."
        )
        for mkey in ("resnet18", "cnn"):
            if mkey not in eval_dicts:
                continue
            ev = eval_dicts[mkey]
            st.markdown(f"<div class='section-title'>{ev['display_name']} — Per-Class Breakdown</div>", unsafe_allow_html=True)
            hc_col, pair_col = st.columns(2, gap="large")
            with hc_col:
                pc_df = pd.DataFrame(sorted(ev["per_class"], key=lambda d: d["f1"]))
                pc_df = pc_df[["class_id", "short_name", "support", "precision", "recall", "f1", "most_confused_with_name"]]
                pc_df.columns = ["ID", "Class", "Support", "Precision", "Recall", "F1", "Top Confusion"]
                st.dataframe(pc_df, hide_index=True, width="stretch")
            with pair_col:
                cp_df = pd.DataFrame(ev["top_confusion_pairs"])
                cp_df.columns = ["True ID", "True Class", "Pred ID", "Pred Class", "Count", "% of True"]
                st.dataframe(cp_df, hide_index=True, width="stretch")


def render_explorer_tab():
    st.caption(
        "Explore the Galaxy10 DECaLS dataset (17,736 images across 10 classes), HDF5 structure, "
        "train/val/test split balance, sample gallery, and morphology reference guide."
    )
    summary = load_json(OUTPUTS_DIR / "hdf5_summary.json")
    split_sum = load_json(OUTPUTS_DIR / "split_summary.json")

    if summary:
        d1, d2, d3, d4 = st.columns(4)
        d1.markdown(kpi_card("Total Galaxies", f"{summary['total_images']:,}", "256×256 → 224×224", "neu", "#22d3ee"), unsafe_allow_html=True)
        d2.markdown(kpi_card("HDF5 Size", f"{summary['file_size_mb']:,.1f} MB", "6 verified keys", "neu", "#818cf8"), unsafe_allow_html=True)
        d3.markdown(kpi_card("Classes", "10", "Galaxy Zoo labels", "neu", "#c084fc"), unsafe_allow_html=True)
        d4.markdown(kpi_card("Imbalance Ratio", f"{summary['imbalance_ratio_max_min']}×", "92 NaN redshifts", "neg", "#fbbf24"), unsafe_allow_html=True)
        st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    dist_img = get_plot_path("class_distribution.png")
    if dist_img.exists():
        st.image(str(dist_img), width="stretch")

    sub_grid, sub_schema, sub_guide = st.tabs(["🖼️ Sample Gallery (All 10 Classes)", "🧬 HDF5 Schema & Splits", "📖 Morphology Guide"])

    with sub_grid:
        grid_img = get_plot_path("sample_galaxies.png")
        if grid_img.exists():
            st.image(str(grid_img), width="stretch")

    with sub_schema:
        if summary:
            ds_rows = [
                {
                    "Dataset Key": k,
                    "Shape": str(v["shape"]),
                    "Dtype": v["dtype"],
                    "Min": v.get("min", v.get("sample_pixel_min", "—")),
                    "Max": v.get("max", v.get("sample_pixel_max", "—")),
                    "Missing / NaN": v.get("missing_or_nan", 0),
                }
                for k, v in summary["datasets"].items()
            ]
            st.dataframe(pd.DataFrame(ds_rows), hide_index=True, width="stretch")
        if split_sum:
            st.markdown(
                f"""
                <div class="explain-box" style="margin-top:0.8rem;">
                    <b>Preprocessing &amp; Split Pipeline</b><br/>
                    &bull; Input resolution: <code>{split_sum['img_size']} × {split_sum['img_size']} × 3</code> RGB &nbsp;|&nbsp;
                    Stratified split (seed={split_sum['seed']}): <b>Train {split_sum['train_count']:,}</b> (70%) /
                    <b>Val {split_sum['val_count']:,}</b> (15%) / <b>Test {split_sum['test_count']:,}</b> (15%)<br/>
                    &bull; Normalization: ImageNet mean <code>{split_sum['normalization']['mean']}</code>, std <code>{split_sum['normalization']['std']}</code><br/>
                    &bull; Augmentations available: H/V flips, 360° rotation, small-scale zoom/shift affine transforms.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with sub_guide:
        col_l, col_r = st.columns(2, gap="medium")
        for cid in range(NUM_CLASSES):
            info = GALAXY_CLASSES[cid]
            chips = "".join(f'<span class="feat-chip">✦ {f}</span>' for f in info.key_features)
            html = (
                f'<div class="morph-card" style="--c:{info.color_hex};">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">'
                f'<span style="font-weight:700;color:#f8fafc;font-size:1.0rem;">Class {cid}: {info.name}</span>'
                f'<span class="badge">{info.hubble_type}</span></div>'
                f'<p style="color:#cbd5e1;font-size:0.87rem;line-height:1.5;margin:0 0 0.5rem 0;">{info.description}</p>'
                f'<div>{chips}</div>'
                f'<p style="color:#94a3b8;font-size:0.8rem;margin:0.45rem 0 0 0;">{info.astrophysical_notes}</p></div>'
            )
            with (col_l if cid % 2 == 0 else col_r):
                st.markdown(html, unsafe_allow_html=True)


def render_about_tab():
    st.markdown("<div class='section-title'>🌌 What is AstroClass?</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="explain-box">
            <b>AstroClass</b> is an AI-powered galaxy morphology classifier built with PyTorch and Streamlit.
            Modern astronomical sky surveys capture millions of galaxy images, making manual classification slow.
            AstroClass automatically analyzes a galaxy image, identifies its morphological shape across
            <b>10 Galaxy10 DECaLS categories</b> (from smooth ellipticals and barred spirals to merging and edge-on systems),
            and explains <i>why</i> the model made that prediction using <b>Grad-CAM heatmaps</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>🧭 How to Use This Site</div>", unsafe_allow_html=True)
    g_col1, g_col2 = st.columns(2, gap="large")
    with g_col1:
        st.markdown(
            """
            <div class="morph-card" style="--c:#22d3ee;">
                <div style="font-weight:700;color:#f8fafc;font-size:1.02rem;margin-bottom:0.45rem;">Step-by-Step Workflow</div>
                <ol style="color:#cbd5e1;font-size:0.9rem;line-height:1.65;padding-left:1.2rem;margin:0;">
                    <li>Open the <b>🔭 Classify Galaxy</b> tab.</li>
                    <li>Choose <b>Pick a Galaxy10 DECaLS Sample</b> (instant test with real survey metadata &amp; ground truth) or <b>Upload a Galaxy Image</b> (PNG, JPG, JPEG, WEBP).</li>
                    <li>Use the <b>left sidebar</b> to select <b>ResNet18</b> (recommended), <b>Basic CNN</b>, or <b>Compare Both Models</b> side-by-side.</li>
                    <li>Read the <b>Top-3 predictions</b>, <b>10-class probability chart</b>, and <b>Grad-CAM overlay</b> to see which regions (core, arms, or outer halo) influenced the AI.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g_col2:
        st.markdown(
            """
            <div class="morph-card" style="--c:#c084fc;">
                <div style="font-weight:700;color:#f8fafc;font-size:1.02rem;margin-bottom:0.45rem;">Understanding the Visuals &amp; Controls</div>
                <ul style="color:#cbd5e1;font-size:0.9rem;line-height:1.65;padding-left:1.2rem;margin:0;">
                    <li><b>Warm colors (yellow/orange) in Grad-CAM</b> mark pixels that most strongly increased the predicted class score.</li>
                    <li><b>Grad-CAM Target Class</b> lets you inspect what evidence supports a runner-up class instead of the #1 guess.</li>
                    <li><b>Contrast Preview (CLAHE)</b> reveals faint outer spiral arms or tidal tails visually without changing model inputs.</li>
                    <li><b>Confidence scores</b> are model probabilities, not guaranteed scientific certainty.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>✨ Key Features of AstroClass</div>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3, gap="medium")
    features = [
        ("#8b5cf6", "🤖 Dual Deep-Learning Models", "Compare a custom 4-stage <b>Basic CNN</b> (55.2% test acc) against a fine-tuned <b>ResNet18</b> transfer-learning model (<b>82.7% test acc</b>, <b>97.5% Top-3</b>)."),
        ("#34d399", "🔥 Explainable AI (Grad-CAM)", "Generates saliency heatmaps, overlays, core/mid-disk/outer-halo attention shares, and plain-English morphological explanations."),
        ("#fbbf24", "🛰️ Survey Metadata &amp; Analytics", "Displays real Galaxy10 DECaLS coordinates (RA/Dec), redshift, pixel scale, confusion matrices, learning curves, and a 10-class morphology guide."),
    ]
    for col, (color, title, body) in zip((f1, f2, f3), features):
        col.markdown(
            f'<div class="morph-card" style="--c:{color};"><div style="font-weight:700;color:#f8fafc;margin-bottom:0.35rem;">{title}</div>'
            f'<p style="color:#cbd5e1;font-size:0.86rem;line-height:1.5;margin:0;">{body}</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>📖 Astronomy &amp; AI Glossary (Plain-English Meanings)</div>", unsafe_allow_html=True)
    glossary = [
        ("Galaxy Morphology", "The visual shape and structure of a galaxy (e.g., smooth oval, spiral arms, central bar, edge-on disk, or colliding/disturbed)."),
        ("Hubble Type (E, S, SB, Pec)", "Classic astronomy shorthand: E0–E7 = Smooth Elliptical (round to cigar), S = Unbarred Spiral, SB = Barred Spiral, Pec = Peculiar / Merging."),
        ("Central Bulge & Disk", "The bulge is the bright, rounded central core of older stars; the disk is the flatter outer plane where spiral arms and young blue stars live."),
        ("Barred vs. Unbarred Spiral", "Barred spirals have a straight bright bar of stars cutting across the center before the arms curve out; unbarred spirals wind directly from the core."),
        ("Right Ascension (RA) & Declination (Dec)", "Celestial sky coordinates—just like longitude (RA) and latitude (Dec) on Earth, measured in degrees."),
        ("Redshift (z)", "How much a galaxy's light is stretched by the expansion of the universe. Higher redshift generally means a farther, earlier galaxy."),
        ("Pixel Scale (arcsec/px)", "How wide a patch of sky each single pixel represents, in arcseconds (1/3600th of a degree)."),
        ("Basic CNN vs. ResNet18", "Basic CNN is a smaller 4-layer network trained from scratch (423K params). ResNet18 (11.2M params) uses residual skip connections and pre-learned visual features (transfer learning)."),
        ("Grad-CAM Heatmap", "Gradient-weighted Class Activation Mapping—highlights the exact image regions that pushed the neural network toward a chosen class."),
        ("CLAHE Contrast Preview", "Contrast Limited Adaptive Histogram Equalization—a visual enhancement toggle that brings out faint outer spiral arms or tidal tails without changing AI predictions."),
    ]
    gl_l, gl_r = st.columns(2, gap="medium")
    for idx, (term, definition) in enumerate(glossary):
        with (gl_l if idx % 2 == 0 else gl_r):
            st.markdown(
                f'<div class="glossary-card"><div class="glossary-term">{term}</div><p class="glossary-def">{definition}</p></div>',
                unsafe_allow_html=True,
            )


def main():
    load_styles()
    eval_res = load_json(OUTPUTS_DIR / "eval_resnet18.json")
    eval_cnn = load_json(OUTPUTS_DIR / "eval_cnn.json")
    render_hero(eval_res)

    available_models = [m for m in ("resnet18", "cnn") if (MODELS_DIR / f"{m}_best.pt").exists()]
    if not available_models:
        st.error("No trained model checkpoints found in `models/`. Run `python -m src.train --model both`.")
        return

    selected_mode, cam_alpha, cam_target_choice, show_clahe = render_sidebar(available_models, eval_res, eval_cnn)
    render_quick_guide()

    tab_classify, tab_eval, tab_data, tab_guide = st.tabs(
        ["🔭 Classify Galaxy", "📊 Model Evaluation & Benchmarks", "🗂️ Dataset Explorer", "❓ About & How to Use"]
    )
    with tab_classify:
        render_classify_tab(selected_mode, cam_alpha, cam_target_choice, show_clahe)
    with tab_eval:
        render_eval_tab(eval_res, eval_cnn)
    with tab_data:
        render_explorer_tab()
    with tab_guide:
        render_about_tab()


if __name__ == "__main__":
    main()
