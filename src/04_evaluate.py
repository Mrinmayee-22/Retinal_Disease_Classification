"""
src/04_evaluate.py — Full Evaluation + Grad-CAM
Loads predictions from pickle (no rerunning the model),
generates all evaluation plots and Grad-CAM heatmaps.

    python src/04_evaluate.py
"""

import os, sys, pickle, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, precision_recall_fscore_support
)
from config import CFG


# ── Load model (cached) ───────────────────────────────────────────────────────

def load_model():
    keras_ = os.path.join(CFG.SAVED_DIR, "best_model.keras")
    h5 = os.path.join(CFG.SAVED_DIR, "best_model.h5")
    saved = os.path.join(CFG.SAVED_DIR, "saved_model")

    for path in [keras_, h5, saved]:
        if os.path.exists(path):
            try:
                print(f"  Loading model from: {os.path.relpath(path, CFG.BASE_DIR)}")
                return tf.keras.models.load_model(path, compile=False)
            except Exception as e:
                print(f"  Skipping incompatible model at {os.path.relpath(path, CFG.BASE_DIR)}: {e}")

    raise FileNotFoundError("No trained model found. Run: python src/03_train.py")


def load_model_ensemble():
    model_paths = []

    if CFG.USE_ENSEMBLE_EVAL and os.path.isdir(CFG.ENSEMBLE_DIR):
        for name in sorted(os.listdir(CFG.ENSEMBLE_DIR)):
            if name.endswith((".keras", ".h5")):
                model_paths.append(os.path.join(CFG.ENSEMBLE_DIR, name))

    if not model_paths:
        model_paths = [
            os.path.join(CFG.SAVED_DIR, "best_model.keras"),
            os.path.join(CFG.SAVED_DIR, "best_model.h5"),
            os.path.join(CFG.SAVED_DIR, "saved_model"),
        ]

    models = []
    for path in model_paths:
        if not os.path.exists(path):
            continue
        try:
            print(f"  Loading model from: {os.path.relpath(path, CFG.BASE_DIR)}")
            models.append(tf.keras.models.load_model(path, compile=False))
        except Exception as e:
            print(f"  Skipping incompatible model at {os.path.relpath(path, CFG.BASE_DIR)}: {e}")

    if not models:
        raise FileNotFoundError("No trained model found. Run: python src/03_train.py")

    return models


def load_test_dataframe():
    with open(CFG.SPLIT_PKL, "rb") as f:
        splits = pickle.load(f)

    test_df = splits["test"].copy()
    test_df["proc_path"] = test_df.apply(
        lambda r: os.path.join(CFG.PROCESSED_DIR, "test", str(r["diagnosis"]), r["id_code"] + ".png"),
        axis=1,
    )
    test_df = test_df[test_df["proc_path"].apply(os.path.exists)].reset_index(drop=True)
    test_df["label"] = test_df["diagnosis"].astype(str)
    return test_df


def predict_with_tta(models, filepaths):
    all_probs = []
    for path in filepaths:
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (CFG.IMG_SIZE, CFG.IMG_SIZE), interpolation=cv2.INTER_LANCZOS4)

        variants = [
            img_rgb,
            cv2.flip(img_rgb, 1),
        ]
        batch = np.stack([v.astype(np.float32) for v in variants], axis=0)
        model_probs = []
        for model in models:
            probs = model.predict(batch, verbose=0)
            model_probs.append(np.mean(probs, axis=0))
        all_probs.append(np.mean(model_probs, axis=0))

    return np.asarray(all_probs, dtype=np.float32)


# ── Grad-CAM ──────────────────────────────────────────────────────────────────

def get_last_conv(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found.")


def compute_gradcam(model, img_array, class_idx, last_conv):
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv).output, model.output]
    )
    with tf.GradientTape() as tape:
        inp_t = tf.cast(img_array, tf.float32)
        conv_out, preds = grad_model(inp_t)
        score = preds[:, class_idx]

    grads   = tape.gradient(score, conv_out)
    pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_out[0] @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), preds[0].numpy()


def overlay(img_rgb, heatmap, alpha=0.4):
    h, w = img_rgb.shape[:2]
    hm   = cv2.resize(heatmap, (w, h))
    hm_c = cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_JET)
    hm_r = cv2.cvtColor(hm_c, cv2.COLOR_BGR2RGB)
    blend = cv2.addWeighted(img_rgb.astype(np.uint8), 1 - alpha, hm_r, alpha, 0)
    return blend, hm_r


# ── Plot helpers ──────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred):
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    tick    = [f"G{i}\n{CFG.GRADE_LABELS[i]}" for i in range(5)]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("Confusion Matrix", fontsize=14, fontweight="bold")

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=tick, yticklabels=tick,
                linewidths=0.5, linecolor="white")
    axes[0].set_title("Raw Counts")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")

    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Greens", ax=axes[1],
                xticklabels=tick, yticklabels=tick,
                linewidths=0.5, linecolor="white", vmin=0, vmax=1)
    axes[1].set_title("Row-Normalised (Recall per Class)")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")

    out = os.path.join(CFG.CM_DIR, "11_confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.relpath(out, CFG.BASE_DIR)}")
    return cm_norm


def plot_per_class_metrics(y_true, y_pred):
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(5))
    acc = accuracy_score(y_true, y_pred)
    gn  = [f"Grade {i}\n{CFG.GRADE_LABELS[i]}" for i in range(5)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Per-Class Metrics", fontsize=13, fontweight="bold")

    for ax, vals, title in zip(axes, [prec, rec, f1], ["Precision", "Recall", "F1 Score"]):
        bars = ax.bar(gn, vals, color=CFG.GRADE_COLORS, edgecolor="white", linewidth=1.2, width=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
        ax.set_title(title); ax.set_ylim(0, 1.15)
        ax.axhline(acc, color="red", ls="--", lw=1, alpha=0.6, label=f"Accuracy: {acc:.3f}")
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.3)

    out = os.path.join(CFG.PLOTS_DIR, "10_per_class_metrics.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.relpath(out, CFG.BASE_DIR)}")


def plot_training_history():
    if not os.path.exists(CFG.TRAIN_HISTORY_PKL):
        print("  Training history pkl not found — skipping curve plot.")
        return
    with open(CFG.TRAIN_HISTORY_PKL, "rb") as f:
        h = pickle.load(f)

    ep    = range(1, len(h["accuracy"]) + 1)
    p1end = h.get("phase1_epochs", len(h["accuracy"]) // 2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Training History", fontsize=13, fontweight="bold")

    for ax, tr, va, title in zip(
        axes, [h["accuracy"], h["loss"]], [h["val_accuracy"], h["val_loss"]],
        ["Accuracy", "Loss"]
    ):
        ax.plot(ep, tr, color="#3498db", lw=2, label=f"Train {title}")
        ax.plot(ep, va, color="#e74c3c", lw=2, label=f"Val {title}")
        ax.axvline(p1end, color="#2ecc71", ls="--", lw=2,
                   label=f"Fine-tune start (ep {p1end})")
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend()
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    out = os.path.join(CFG.PLOTS_DIR, "09_training_history.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.relpath(out, CFG.BASE_DIR)}")


def plot_gradcam_grid(model, last_conv):
    import glob
    fig, axes = plt.subplots(5, 3, figsize=(15, 25))
    fig.suptitle("Grad-CAM Heatmaps — One Sample Per Grade\n"
                 "Original | Heatmap | Overlay", fontsize=13, fontweight="bold")

    for col, title in enumerate(["Original", "Heatmap", "Overlay"]):
        axes[0][col].set_title(title, fontsize=11, fontweight="bold", pad=8)

    for grade in range(5):
        gdir  = os.path.join(CFG.PROCESSED_DIR, "test", str(grade))
        files = glob.glob(os.path.join(gdir, "*.png"))
        if not files:
            for col in range(3):
                axes[grade][col].axis("off")
                axes[grade][col].text(0.5, 0.5, "No test images",
                                      ha="center", va="center",
                                      transform=axes[grade][col].transAxes)
            continue

        img_path = files[0]
        orig     = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        orig     = cv2.resize(orig, (CFG.IMG_SIZE, CFG.IMG_SIZE))
        inp      = np.expand_dims(orig.astype(np.float32) / 255.0, 0)

        hm, probs = compute_gradcam(model, inp, grade, last_conv)
        blended, hm_rgb = overlay(orig, hm, alpha=0.45)

        conf = probs[grade] * 100
        axes[grade][0].imshow(orig);    axes[grade][0].axis("off")
        axes[grade][0].set_ylabel(
            f"Grade {grade}: {CFG.GRADE_LABELS[grade]}\nConf: {conf:.1f}%",
            fontsize=10, fontweight="bold", color=CFG.GRADE_COLORS[grade],
            rotation=0, labelpad=100, va="center"
        )
        axes[grade][1].imshow(hm_rgb);  axes[grade][1].axis("off")
        axes[grade][2].imshow(blended); axes[grade][2].axis("off")

        ind_path = os.path.join(CFG.GRADCAM_DIR, f"gradcam_grade{grade}.png")
        cv2.imwrite(ind_path, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

        print(f"  Grade {grade}: conf={conf:.1f}%  saved → {os.path.basename(ind_path)}")

    out = os.path.join(CFG.GRADCAM_DIR, "12_gradcam_all_grades.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.relpath(out, CFG.BASE_DIR)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("STEP 04 — Evaluation & Grad-CAM")
    print("=" * 55)

    models = load_model_ensemble()
    test_df = load_test_dataframe()
    y_true = test_df["diagnosis"].to_numpy()

    if CFG.USE_TTA_EVAL:
        print("\nRunning test-time augmentation inference...")
        y_prob = predict_with_tta(models, test_df["proc_path"].tolist())
        y_pred = np.argmax(y_prob, axis=1)
        acc = accuracy_score(y_true, y_pred)
        print(f"  TTA test accuracy: {acc:.4f} ({acc*100:.2f}%)")
    elif os.path.exists(CFG.PREDICTIONS_PKL):
        print(f"\nLoading predictions from PKL: "
              f"{os.path.relpath(CFG.PREDICTIONS_PKL, CFG.BASE_DIR)}")
        with open(CFG.PREDICTIONS_PKL, "rb") as f:
            preds = pickle.load(f)
        y_true = preds["y_true"]
        y_pred = preds["y_pred"]
        y_prob = preds["y_prob"]
        acc    = preds["accuracy"]
        print(f"  Test accuracy: {acc:.4f} ({acc*100:.2f}%)")
    else:
        print("Predictions PKL not found — running standard inference...")
        y_prob = models[0].predict(
            tf.keras.preprocessing.image.ImageDataGenerator().flow_from_dataframe(
                test_df, x_col="proc_path", y_col="label",
                target_size=(CFG.IMG_SIZE, CFG.IMG_SIZE),
                batch_size=CFG.BATCH_SIZE,
                class_mode="categorical",
                classes=["0","1","2","3","4"],
                shuffle=False,
            ),
            verbose=1,
        )
        y_pred = np.argmax(y_prob, axis=1)
        acc    = accuracy_score(y_true, y_pred)

    preds = {"y_true": y_true, "y_pred": y_pred, "y_prob": y_prob,
             "accuracy": float(acc), "filenames": test_df["proc_path"].tolist()}
    with open(CFG.PREDICTIONS_PKL, "wb") as f:
        pickle.dump(preds, f)

    # ── Classification report ──────────────────────────────────────────
    print("\nClassification Report:")
    print("=" * 60)
    target_names = [f"Grade {g}: {CFG.GRADE_LABELS[g]}" for g in range(5)]
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    print(report)

    with open(os.path.join(CFG.OUTPUTS_DIR, "classification_report.txt"), "w") as f:
        f.write(report)

    # ── Plots ──────────────────────────────────────────────────────────
    print("Generating plots...")
    plot_training_history()
    plot_per_class_metrics(y_true, y_pred)
    cm_norm = plot_confusion_matrix(y_true, y_pred)

    # ── Grad-CAM ───────────────────────────────────────────────────────
    print("\nGenerating Grad-CAM heatmaps...")
    model    = models[0]
    last_conv = get_last_conv(model)
    print(f"  Last Conv2D layer: {last_conv}")
    plot_gradcam_grid(model, last_conv)

    # ── Final summary ──────────────────────────────────────────────────
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(5))
    print("\n" + "=" * 55)
    print("EVALUATION COMPLETE")
    print("=" * 55)
    print(f"  Overall accuracy : {acc*100:.2f}%")
    print(f"  Macro precision  : {np.mean(prec):.4f}")
    print(f"  Macro recall     : {np.mean(rec):.4f}")
    print(f"  Macro F1         : {np.mean(f1):.4f}")
    print(f"\nOutputs:")
    print(f"  outputs/plots/")
    print(f"  outputs/confusion_matrix/")
    print(f"  outputs/gradcam_results/")
    print(f"  outputs/classification_report.txt")
    print("\nNext: streamlit run app/streamlit_app.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
