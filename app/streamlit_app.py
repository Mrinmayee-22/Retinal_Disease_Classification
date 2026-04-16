"""
app/streamlit_app.py — Retinal Disease Classifier Frontend
Run: streamlit run app/streamlit_app.py
"""

import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import streamlit as st
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
from collections import defaultdict
from config import CFG

st.set_page_config(
    page_title="Retinal Disease Classifier",
    page_icon="👁",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.grade-box{padding:14px 18px;border-radius:10px;margin:8px 0;}
.metric-row{display:flex;gap:12px;margin:10px 0;}
</style>
""", unsafe_allow_html=True)

GRADE_URGENCY = {
    0: ("Low", "🟢"), 1: ("Moderate", "🟡"),
    2: ("Moderate–High", "🟠"), 3: ("High", "🔴"), 4: ("Critical", "🟣")
}


# ── Cached model load ─────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    for path in [
        os.path.join(CFG.SAVED_DIR, "best_model.keras"),
        os.path.join(CFG.SAVED_DIR, "best_model.h5"),
        os.path.join(CFG.SAVED_DIR, "saved_model"),
    ]:
        if os.path.exists(path):
            try:
                return tf.keras.models.load_model(path, compile=False)
            except Exception:
                continue
    return None


# ── CLAHE preprocessing ───────────────────────────────────────────────────────
def preprocess(img_rgb, size=224, apply_clahe=True):
    img = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LANCZOS4)
    if apply_clahe:
        cl  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        img = cv2.cvtColor(cv2.merge([cl.apply(l), a, b]), cv2.COLOR_LAB2RGB)
    return img


@st.cache_data
def load_demo_candidates():
    """Load one reliable demo image per grade from cached test predictions.

    Priority is given to samples where y_pred == y_true so demo buttons are
    consistent with model behavior during evaluation.
    """
    candidates = {}

    if os.path.exists(CFG.PREDICTIONS_PKL):
        try:
            with open(CFG.PREDICTIONS_PKL, "rb") as f:
                preds = pickle.load(f)

            y_true = preds.get("y_true", [])
            y_pred = preds.get("y_pred", [])
            files = preds.get("filenames", [])

            correct_by_grade = defaultdict(list)
            for t, p, path in zip(y_true, y_pred, files):
                if int(t) == int(p) and os.path.exists(path):
                    correct_by_grade[int(t)].append(path)

            for grade in range(5):
                if correct_by_grade[grade]:
                    candidates[grade] = correct_by_grade[grade][0]
        except Exception:
            # Fall back to folder scan if prediction cache is unavailable.
            pass

    for grade in range(5):
        if grade in candidates:
            continue
        test_dir = os.path.join(CFG.PROCESSED_DIR, "test", str(grade))
        if not os.path.isdir(test_dir):
            continue
        files = sorted([f for f in os.listdir(test_dir) if f.endswith(".png")])
        if files:
            candidates[grade] = os.path.join(test_dir, files[0])

    return candidates


def predict_with_tta(model, image_rgb):
    """Run lightweight TTA for more stable app predictions."""
    variants = [image_rgb, cv2.flip(image_rgb, 1)]
    batch = np.stack([v.astype(np.float32) for v in variants], axis=0)
    probs = model.predict(batch, verbose=0)
    return np.mean(probs, axis=0)


# ── Grad-CAM ──────────────────────────────────────────────────────────────────
def get_last_conv(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None


def compute_gradcam(model, img_arr, class_idx, last_conv):
    gm = tf.keras.Model(inputs=model.inputs,
                        outputs=[model.get_layer(last_conv).output, model.output])
    with tf.GradientTape() as tape:
        inp = tf.cast(img_arr, tf.float32)
        co, preds = gm(inp)
        score = preds[:, class_idx]
    grads   = tape.gradient(score, co)
    pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))
    hm      = co[0] @ pooled[..., tf.newaxis]
    hm      = tf.squeeze(hm)
    hm      = tf.maximum(hm, 0) / (tf.math.reduce_max(hm) + 1e-8)
    return hm.numpy(), preds[0].numpy()


def make_overlay(orig, hm, alpha=0.4):
    h, w = orig.shape[:2]
    hm_r = cv2.resize(hm, (w, h))
    hm_c = cv2.applyColorMap(np.uint8(255 * hm_r), cv2.COLORMAP_JET)
    hm_rgb = cv2.cvtColor(hm_c, cv2.COLOR_BGR2RGB)
    blend = cv2.addWeighted(orig.astype(np.uint8), 1 - alpha, hm_rgb, alpha, 0)
    return blend, hm_rgb


# ── Confidence chart ──────────────────────────────────────────────────────────
def confidence_chart(probs):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    grades  = [f"G{i}: {CFG.GRADE_LABELS[i]}" for i in range(5)]
    ax.barh(grades, probs * 100, color=CFG.GRADE_COLORS, edgecolor="white", linewidth=0.8)
    for i, v in enumerate(probs * 100):
        if v > 3:
            ax.text(v - 0.5, i, f"{v:.1f}%", va="center", ha="right",
                    fontsize=9, fontweight="bold", color="white")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Confidence (%)")
    ax.set_title("Prediction Confidence per Grade", fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    apply_clahe  = st.toggle("CLAHE Enhancement", value=True)
    show_gradcam = st.toggle("Show Grad-CAM Heatmap", value=True)
    gc_alpha     = st.slider("Heatmap Opacity", 0.2, 0.8, 0.4, 0.05)

    st.markdown("---")
    st.markdown("## 📊 Grade Guide")
    for g in range(5):
        u, icon = GRADE_URGENCY[g]
        st.markdown(f"{icon} **Grade {g}** — {CFG.GRADE_LABELS[g]}")

    st.markdown("---")

    # Show training summary if pkl exists
    if os.path.exists(CFG.TRAIN_HISTORY_PKL):
        with open(CFG.TRAIN_HISTORY_PKL, "rb") as f:
            h = pickle.load(f)
        st.markdown("## 📈 Training Results")
        st.metric("Phase 1 Best Val Acc",
                  f"{h.get('phase1_best_val_acc', 0)*100:.1f}%")
        st.metric("Phase 2 Best Val Acc",
                  f"{h.get('phase2_best_val_acc', 0)*100:.1f}%")


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════
st.markdown("## 👁 Retinal Disease Classifier")
st.markdown("*AI-powered diabetic retinopathy grading with Grad-CAM explainability*")

# Load model
with st.spinner("Loading model..."):
    model = load_model()

if model is None:
    st.error(
        "**Model not found.**\n\n"
        "Run training first:\n```\npython src/03_train.py\n```"
    )
    st.stop()

st.success(f"Model ready — {model.count_params():,} parameters")
last_conv = get_last_conv(model)
demo_candidates = load_demo_candidates()

st.markdown("---")
st.markdown("### 📤 Upload a Retinal Fundus Image")
uploaded = st.file_uploader("PNG or JPG", type=["png", "jpg", "jpeg"])

# Demo buttons from test set
st.markdown("**Or try a sample from the test set:**")
dcols = st.columns(5)
demo_img = None
for g, col in enumerate(dcols):
    with col:
        path = demo_candidates.get(g)
        if path and st.button(f"Grade {g}\n{CFG.GRADE_LABELS[g]}", key=f"d{g}",
                              use_container_width=True):
            bgr = cv2.imread(path)
            if bgr is not None:
                demo_img = (
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                    f"Demo Grade {g}",
                    True,
                    g,
                )

# Determine input
to_process = None
if uploaded:
    arr = np.array(Image.open(uploaded).convert("RGB"))
    to_process = (arr, uploaded.name, False, None)
elif demo_img:
    to_process = demo_img

if to_process is not None:
    img_arr, img_name, is_processed_demo, demo_grade = to_process
    st.markdown("---")

    # Preprocess: demo samples from processed/test are already CLAHE-enhanced.
    processed = preprocess(
        img_arr,
        CFG.IMG_SIZE,
        apply_clahe=(apply_clahe and not is_processed_demo),
    )
    model_inp = np.expand_dims(processed.astype(np.float32), 0)

    # Predict
    with st.spinner("Running inference..."):
        probs = predict_with_tta(model, processed)
        pred  = int(np.argmax(probs))
        conf  = float(probs[pred]) * 100

    if is_processed_demo and demo_grade is not None:
        if pred != int(demo_grade):
            st.warning(
                f"Demo sample label is Grade {demo_grade}, but the model predicted Grade {pred}. "
                "Please retrain the model or refresh the checkpoints for better demo reliability."
            )

    # Grad-CAM
    blend_img = hm_img = None
    if show_gradcam and last_conv:
        with st.spinner("Computing Grad-CAM..."):
            hm, _ = compute_gradcam(model, model_inp, pred, last_conv)
            blend_img, hm_img = make_overlay(processed, hm, gc_alpha)

    # ── Results layout ─────────────────────────────────────────────────
    st.markdown(f"### Results — `{img_name}`")
    col_img, col_res = st.columns([1.2, 1])

    with col_img:
        if show_gradcam and blend_img is not None:
            t1, t2, t3 = st.tabs(["Overlay", "Heatmap", "Original"])
            with t1: st.image(blend_img, caption="Grad-CAM overlay", use_column_width=True)
            with t2: st.image(hm_img,    caption="Raw heatmap", use_column_width=True)
            with t3: st.image(processed, caption="Preprocessed input", use_column_width=True)
        else:
            st.image(processed, use_column_width=True)

    with col_res:
        color  = CFG.GRADE_COLORS[pred]
        u, icon = GRADE_URGENCY[pred]
        st.markdown(f"""
<div style='background:{color}22;border-left:5px solid {color};
border-radius:8px;padding:16px;margin-bottom:12px;'>
  <div style='font-size:2rem;font-weight:700;color:{color};'>Grade {pred}</div>
  <div style='font-size:1.1rem;font-weight:600;color:#333;'>{CFG.GRADE_LABELS[pred]}</div>
  <div style='font-size:0.9rem;color:#666;margin-top:4px;'>{icon} Urgency: {u}</div>
</div>""", unsafe_allow_html=True)

        st.markdown(f"**Confidence: {conf:.1f}%**")
        st.progress(conf / 100)
        st.markdown(f"> {CFG.GRADE_DESCRIPTIONS[pred]}")

        m1, m2 = st.columns(2)
        m1.metric("Grade", f"{pred} / 4")
        m2.metric("Confidence", f"{conf:.1f}%")

        st.markdown("**All class probabilities:**")
        fig = confidence_chart(probs)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Top 3
    st.markdown("---")
    st.markdown("### Top Predictions")
    top3 = np.argsort(probs)[::-1][:3]
    cols = st.columns(3)
    for rank, (col, idx) in enumerate(zip(cols, top3)):
        c = CFG.GRADE_COLORS[idx]
        with col:
            st.markdown(f"""
<div style='background:{c}18;border:1.5px solid {c}44;border-radius:10px;
padding:14px;text-align:center;'>
  <div style='font-size:0.75rem;color:#888;font-weight:600;'>RANK #{rank+1}</div>
  <div style='font-size:1.5rem;font-weight:700;color:{c};'>Grade {idx}</div>
  <div style='font-size:0.9rem;color:#555;'>{CFG.GRADE_LABELS[idx]}</div>
  <div style='font-size:1.1rem;font-weight:600;margin-top:6px;'>{probs[idx]*100:.1f}%</div>
</div>""", unsafe_allow_html=True)

    if show_gradcam:
        st.markdown("---")
        st.info("""**Grad-CAM explains the prediction:**
Red/warm = high attention (model focused here) | Blue/cool = low attention.
The model should focus on lesions, microaneurysms, haemorrhages near the optic disc.""")

    st.warning("⚠️ For educational use only. Not a certified medical diagnostic tool.")

else:
    st.info("👆 Upload an image or click a grade sample button above to begin.")
    c1, c2, c3 = st.columns(3)
    with c1: st.markdown("**1. Classify**\n- Grade 0–4 prediction\n- Confidence per class")
    with c2: st.markdown("**2. Explain**\n- Grad-CAM overlay\n- Model attention regions")
    with c3: st.markdown("**3. Report**\n- Grade description\n- Clinical urgency")
