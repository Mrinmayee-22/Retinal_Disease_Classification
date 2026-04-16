"""
src/03_train.py — Model Training
EfficientNetB4 transfer learning with:
  - Oversampled training data (from pkl split)
  - Focal loss  (fixes "always predicts Grade 0")
  - Amplified class weights
  - Phase 1: frozen base, train head only
  - Phase 2: unfreeze top 30 layers, fine-tune

Saves model + full training history to pickle.

    python src/03_train.py
"""

import os, sys, pickle, json, random, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import glob
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, accuracy_score
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import CFG


# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = CFG.SEED
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)


# ── Focal loss ─────────────────────────────────────────────────────────────────

def focal_loss(gamma: float = 2.0, alpha_tensor=None):
    """
    Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    gamma=0 → standard cross-entropy
    gamma=2 → standard focal (reduces easy-example loss, focuses on hard ones)
    """
    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        ce     = -y_true * tf.math.log(y_pred)
        fl     = tf.pow(1.0 - y_pred, gamma) * ce
        if alpha_tensor is not None:
            alpha_t = tf.reduce_sum(tf.cast(alpha_tensor, tf.float32) * y_true,
                                    axis=-1, keepdims=True)
            fl = alpha_t * fl
        return tf.reduce_mean(tf.reduce_sum(fl, axis=-1))
    return loss


# ── Build EfficientNetB4 model ────────────────────────────────────────────────

def build_model():
    inp  = keras.Input(shape=(CFG.IMG_SIZE, CFG.IMG_SIZE, 3), name="input")
    base = EfficientNetB4(
        include_top=False,
        weights="imagenet",         # pretrained — key to transfer learning
        input_tensor=inp
    )
    base.trainable = False          # fully frozen for Phase 1

    x = base.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn")(x)
    x = layers.Dense(CFG.DENSE_1, activation="relu", name="d512")(x)
    x = layers.Dropout(CFG.DROPOUT_1, name="drop1")(x)
    x = layers.Dense(CFG.DENSE_2, activation="relu", name="d256")(x)
    x = layers.Dropout(CFG.DROPOUT_2, name="drop2")(x)
    out = layers.Dense(CFG.NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = Model(inputs=inp, outputs=out, name="RetinalDR_EfficientNetB4")
    return model, base


# ── Data generators from pickle split ─────────────────────────────────────────

def build_generators():
    if not os.path.exists(CFG.SPLIT_PKL):
        raise FileNotFoundError(
            "Split pickle not found. Run: python src/02_preprocess.py"
        )

    with open(CFG.SPLIT_PKL, "rb") as f:
        splits = pickle.load(f)

    train_df = splits["train"].copy()
    val_df   = splits["val"].copy()
    test_df  = splits["test"].copy()

    # Add processed path (CLAHE images, not raw)
    def proc_path(row, split):
        return os.path.join(
            CFG.PROCESSED_DIR, split, str(row["diagnosis"]), row["id_code"] + ".png"
        )

    train_df["proc_path"] = train_df.apply(lambda r: proc_path(r, "train"), axis=1)
    val_df["proc_path"]   = val_df.apply(lambda r: proc_path(r, "validation"), axis=1)
    test_df["proc_path"]  = test_df.apply(lambda r: proc_path(r, "test"), axis=1)

    # Filter to only rows whose processed file actually exists
    train_df = train_df[train_df["proc_path"].apply(os.path.exists)].reset_index(drop=True)
    val_df   = val_df[val_df["proc_path"].apply(os.path.exists)].reset_index(drop=True)
    test_df  = test_df[test_df["proc_path"].apply(os.path.exists)].reset_index(drop=True)

    if CFG.USE_CYCLEGAN_AUG:
        train_df = add_synthetic_samples(
            train_df=train_df,
            synth_dir=CFG.CYCLEGAN_DIR,
            max_per_class=CFG.CYCLEGAN_MAX_PER_CLASS,
            source_tag="cyclegan",
        )

    if CFG.USE_STYLEGAN_AUG:
        train_df = add_synthetic_samples(
            train_df=train_df,
            synth_dir=CFG.STYLEGAN_DIR,
            max_per_class=CFG.STYLEGAN_MAX_PER_CLASS,
            source_tag="stylegan",
        )

    print("\nTraining class distribution (after augmentation):")
    train_counts = train_df["diagnosis"].value_counts().sort_index()
    for g in range(5):
        print(f"  Grade {g}: {int(train_counts.get(g, 0))}")

    train_df["label"] = train_df["diagnosis"].astype(str)
    val_df["label"]   = val_df["diagnosis"].astype(str)
    test_df["label"]  = test_df["diagnosis"].astype(str)

    CLASS_LIST = ["0", "1", "2", "3", "4"]

    train_gen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.05,
        height_shift_range=0.05,
        horizontal_flip=True,
        zoom_range=0.10,
        brightness_range=[0.9, 1.1],
        shear_range=0.05,
        fill_mode="reflect"
    ).flow_from_dataframe(
        train_df, x_col="proc_path", y_col="label",
        target_size=(CFG.IMG_SIZE, CFG.IMG_SIZE),
        batch_size=CFG.BATCH_SIZE,
        class_mode="categorical",
        classes=CLASS_LIST,
        shuffle=True, seed=SEED
    )

    if CFG.USE_MIXUP or CFG.USE_CUTMIX:
        train_gen = MixUpCutMixSequence(
            train_gen,
            use_mixup=CFG.USE_MIXUP,
            use_cutmix=CFG.USE_CUTMIX,
            mixup_alpha=CFG.MIXUP_ALPHA,
            cutmix_alpha=CFG.CUTMIX_ALPHA,
            mix_prob=CFG.MIX_AUG_PROB,
        )

    val_gen = ImageDataGenerator().flow_from_dataframe(
        val_df, x_col="proc_path", y_col="label",
        target_size=(CFG.IMG_SIZE, CFG.IMG_SIZE),
        batch_size=CFG.BATCH_SIZE,
        class_mode="categorical",
        classes=CLASS_LIST, shuffle=False
    )

    test_gen = ImageDataGenerator().flow_from_dataframe(
        test_df, x_col="proc_path", y_col="label",
        target_size=(CFG.IMG_SIZE, CFG.IMG_SIZE),
        batch_size=CFG.BATCH_SIZE,
        class_mode="categorical",
        classes=CLASS_LIST, shuffle=False
    )

    return train_gen, val_gen, test_gen


def add_synthetic_samples(
    train_df: pd.DataFrame,
    synth_dir: str,
    max_per_class: int,
    source_tag: str,
) -> pd.DataFrame:
    """Append optional synthetic images from a graded folder structure."""
    if not os.path.isdir(synth_dir):
        print(f"  {source_tag} dir not found: {os.path.relpath(synth_dir, CFG.BASE_DIR)}")
        print("  Continuing with real images only.")
        return train_df

    parts = [train_df]
    added_total = 0
    exts = ("*.png", "*.jpg", "*.jpeg")

    print(f"\nLooking for {source_tag} synthetic images...")
    for grade in range(5):
        gdir = os.path.join(synth_dir, str(grade))
        if not os.path.isdir(gdir):
            print(f"  Grade {grade}: no folder")
            continue

        files = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(gdir, ext)))

        if len(files) == 0:
            print(f"  Grade {grade}: 0 synthetic images")
            continue

        rng = np.random.default_rng(SEED + grade)
        keep_n = min(len(files), int(max_per_class))
        if len(files) > keep_n:
            files = rng.choice(files, size=keep_n, replace=False).tolist()

        syn_df = pd.DataFrame({
            "id_code": [f"{source_tag}_g{grade}_{i}" for i in range(len(files))],
            "diagnosis": grade,
            "proc_path": files,
        })
        parts.append(syn_df)
        added_total += len(syn_df)
        print(f"  Grade {grade}: +{len(syn_df)} synthetic")

    if added_total == 0:
        print("  No synthetic images found. Continuing with real images only.")
        return train_df

    merged = pd.concat(parts, ignore_index=True)
    merged = merged.sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f"  Added total synthetic images: {added_total}")
    print(f"  New training rows: {len(merged)}")
    return merged


# ── Load class weights ─────────────────────────────────────────────────────────

def load_class_weights():
    if not os.path.exists(CFG.CLASS_WEIGHTS_PKL):
        raise FileNotFoundError(
            "Class weights not found. Run: python src/01_eda.py"
        )
    with open(CFG.CLASS_WEIGHTS_PKL, "rb") as f:
        w = pickle.load(f)
    return w["scaled"]


# ── Compile helper ─────────────────────────────────────────────────────────────

def compile_model(model, lr, loss_fn):
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss=loss_fn,
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ]
    )


def ordinal_focal_loss(gamma: float = 2.0, alpha_tensor=None, ordinal_lambda: float = 0.15):
    """Focal loss plus a small ordinal-distance penalty on the expected class index."""
    class_indices = tf.cast(tf.range(CFG.NUM_CLASSES), tf.float32)

    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        ce     = -y_true * tf.math.log(y_pred)
        fl     = tf.pow(1.0 - y_pred, gamma) * ce
        if alpha_tensor is not None:
            alpha_t = tf.reduce_sum(tf.cast(alpha_tensor, tf.float32) * y_true,
                                    axis=-1, keepdims=True)
            fl = alpha_t * fl

        focal_term = tf.reduce_mean(tf.reduce_sum(fl, axis=-1))
        true_idx = tf.reduce_sum(y_true * class_indices, axis=-1)
        pred_idx = tf.reduce_sum(y_pred * class_indices, axis=-1)
        ordinal_term = tf.reduce_mean(tf.abs(true_idx - pred_idx))

        return focal_term + ordinal_lambda * ordinal_term

    return loss


class MixUpCutMixSequence(keras.utils.Sequence):
    def __init__(self, base_sequence, use_mixup=True, use_cutmix=True,
                 mixup_alpha=0.2, cutmix_alpha=1.0, mix_prob=0.8):
        self.base_sequence = base_sequence
        self.use_mixup = use_mixup
        self.use_cutmix = use_cutmix
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.mix_prob = mix_prob

    def __len__(self):
        return len(self.base_sequence)

    def __getitem__(self, index):
        x1, y1 = self.base_sequence[index]
        if not self.use_mixup and not self.use_cutmix:
            return x1, y1
        if np.random.rand() > self.mix_prob:
            return x1, y1

        other_index = np.random.randint(0, len(self.base_sequence))
        x2, y2 = self.base_sequence[other_index]

        if self.use_cutmix and np.random.rand() < 0.5:
            return self._cutmix_batch(x1, y1, x2, y2)
        return self._mixup_batch(x1, y1, x2, y2)

    def on_epoch_end(self):
        if hasattr(self.base_sequence, "on_epoch_end"):
            self.base_sequence.on_epoch_end()

    def _mixup_batch(self, x1, y1, x2, y2):
        alpha = self.mixup_alpha if self.mixup_alpha > 0 else 0.2
        lam = np.random.beta(alpha, alpha)
        x = lam * x1 + (1.0 - lam) * x2
        y = lam * y1 + (1.0 - lam) * y2
        return x, y

    def _cutmix_batch(self, x1, y1, x2, y2):
        alpha = self.cutmix_alpha if self.cutmix_alpha > 0 else 1.0
        lam = np.random.beta(alpha, alpha)
        batch_size, height, width = x1.shape[0], x1.shape[1], x1.shape[2]
        x = x1.copy()
        y = y1.copy()

        for i in range(batch_size):
            cut_ratio = np.sqrt(1.0 - lam)
            cut_w = int(width * cut_ratio)
            cut_h = int(height * cut_ratio)

            center_x = np.random.randint(width)
            center_y = np.random.randint(height)

            x1b = np.clip(center_x - cut_w // 2, 0, width)
            y1b = np.clip(center_y - cut_h // 2, 0, height)
            x2b = np.clip(center_x + cut_w // 2, 0, width)
            y2b = np.clip(center_y + cut_h // 2, 0, height)

            x[i, y1b:y2b, x1b:x2b, :] = x2[i, y1b:y2b, x1b:x2b, :]
            area = (x2b - x1b) * (y2b - y1b)
            lam_adj = 1.0 - (area / float(width * height))
            y[i] = lam_adj * y1[i] + (1.0 - lam_adj) * y2[i]

        return x, y


# ── Sanity check ──────────────────────────────────────────────────────────────

def sanity_check(model, val_gen):
    val_gen.reset()
    preds = np.argmax(model.predict(val_gen, verbose=0), axis=1)
    trues = val_gen.classes
    pc    = Counter(preds)
    acc   = np.mean(preds == trues)

    print(f"\n  Val accuracy: {acc:.4f}")
    all_ok = True
    for g in range(5):
        n   = pc.get(g, 0)
        flg = "" if n > 0 else "  ← NEVER PREDICTED"
        print(f"  Grade {g} ({CFG.GRADE_LABELS[g]:>14}): {n:>4} predictions{flg}")
        if n == 0: all_ok = False

    return all_ok, acc


# ── Plot training curves ───────────────────────────────────────────────────────

def plot_history(history_dict: dict, phase1_end: int):
    acc   = history_dict["accuracy"]
    vacc  = history_dict["val_accuracy"]
    loss  = history_dict["loss"]
    vloss = history_dict["val_loss"]
    ep    = range(1, len(acc) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Training History — Phase 1 (head) + Phase 2 (fine-tune)",
                 fontsize=13, fontweight="bold")

    for ax, train_h, val_h, title in zip(
        axes, [acc, loss], [vacc, vloss], ["Accuracy", "Loss"]
    ):
        ax.plot(ep, train_h, color="#3498db", lw=2, label=f"Train {title}")
        ax.plot(ep, val_h,   color="#e74c3c", lw=2, label=f"Val {title}")
        ax.axvline(phase1_end, color="#2ecc71", ls="--", lw=2,
                   label=f"Fine-tune start (ep {phase1_end})")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    out = os.path.join(CFG.PLOTS_DIR, "09_training_history.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.relpath(out, CFG.BASE_DIR)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("STEP 03 — Transfer Learning Training (EfficientNetB4)")
    print("=" * 60)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow : {tf.__version__}")
    print(f"GPU        : {[g.name for g in gpus] if gpus else 'None (CPU mode)'}")

    # ── Check if already trained ───────────────────────────────────────
    keras_path = os.path.join(CFG.SAVED_DIR, "best_model.keras")
    h5_path = os.path.join(CFG.SAVED_DIR, "best_model.h5")
    legacy_saved_path = os.path.join(CFG.SAVED_DIR, "saved_model")
    if any(os.path.exists(p) for p in [keras_path, h5_path, legacy_saved_path]) and os.path.exists(CFG.TRAIN_HISTORY_PKL):
        existing_model_path = next(
            p for p in [keras_path, h5_path, legacy_saved_path] if os.path.exists(p)
        )
        print(f"\nTrained model found: {os.path.relpath(existing_model_path, CFG.BASE_DIR)}")
        print(f"History PKL found  : {os.path.relpath(CFG.TRAIN_HISTORY_PKL, CFG.BASE_DIR)}")
        print("Skipping training. Delete models/trained_model/best_model.keras to retrain.")
        print("\nNext: python src/04_evaluate.py")
        return

    # ── Load class weights ─────────────────────────────────────────────
    print("\nLoading class weights...")
    class_weights = load_class_weights()
    for g in range(5):
        print(f"  Grade {g}: {class_weights[g]:.4f}")

    # ── Build focal loss ───────────────────────────────────────────────
    w_vals   = np.array([class_weights[g] for g in range(5)], dtype=np.float32)
    alpha    = w_vals / w_vals.sum()
    loss_fn  = ordinal_focal_loss(
        gamma=CFG.FOCAL_GAMMA,
        alpha_tensor=tf.constant(alpha),
        ordinal_lambda=CFG.ORDINAL_LAMBDA,
    )
    print(f"\nOrdinal focal loss (gamma={CFG.FOCAL_GAMMA}, lambda={CFG.ORDINAL_LAMBDA}).")

    # ── Build generators ───────────────────────────────────────────────
    print("\nBuilding data generators from pickle split...")
    train_gen, val_gen, test_gen = build_generators()
    print(f"  Train batches : {len(train_gen)}")
    print(f"  Val batches   : {len(val_gen)}")
    print(f"  Test batches  : {len(test_gen)}")

    # ── Build model ────────────────────────────────────────────────────
    print("\nBuilding EfficientNetB4 model (downloading ImageNet weights if needed)...")
    model, base = build_model()
    head_p = sum(np.prod(w.shape) for w in model.trainable_weights)
    base_p = sum(np.prod(w.shape) for w in model.non_trainable_weights)
    print(f"  Head params   : {head_p:,}  ← trains in Phase 1")
    print(f"  Frozen params : {base_p:,}  ← EfficientNetB4 pretrained")

    # ──────────────────────────────────────────────────────────────────
    # PHASE 1 — Train head only (base frozen)
    # ──────────────────────────────────────────────────────────────────
    compile_model(model, CFG.PHASE1_LR, loss_fn)

    cb1 = [
        ModelCheckpoint(
            os.path.join(CFG.CKPT_DIR, "phase1_best.keras"),
            monitor="val_accuracy", save_best_only=True, mode="max", verbose=1
        ),
        EarlyStopping(
            monitor="val_accuracy", patience=CFG.PHASE1_PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
        CSVLogger(os.path.join(CFG.LOGS_DIR, "phase1_log.csv")),
    ]

    print("\n" + "=" * 55)
    print(f"PHASE 1 — Head only | LR={CFG.PHASE1_LR} | Max ep={CFG.PHASE1_EPOCHS}")
    print("Base: FROZEN | Training: Dense(512)→Dense(256)→Dense(5)")
    print("=" * 55)

    h1 = model.fit(
        train_gen,
        epochs=CFG.PHASE1_EPOCHS,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=cb1,
        verbose=1
    )
    p1_best = max(h1.history["val_accuracy"])
    print(f"\nPhase 1 done. Best val accuracy: {p1_best:.4f} ({p1_best*100:.2f}%)")

    # ── Sanity check ───────────────────────────────────────────────────
    print("\nSanity check — are all grades predicted?")
    ok, _ = sanity_check(model, val_gen)
    if not ok:
        print("\nWARNING: Not all grades predicted after Phase 1.")
        print("Consider increasing PHASE1_EPOCHS in config.py before fine-tuning.")

    # ──────────────────────────────────────────────────────────────────
    # PHASE 2 — Fine-tune top layers
    # ──────────────────────────────────────────────────────────────────
    base.trainable = True
    for layer in base.layers[:-CFG.UNFREEZE_LAYERS]:
        layer.trainable = False
    unfrozen = sum(1 for l in base.layers if l.trainable)
    print(f"\nUnfrozen: {unfrozen} / {len(base.layers)} base layers")

    compile_model(model, CFG.PHASE2_LR, loss_fn)

    cb2 = [
        ModelCheckpoint(
            os.path.join(CFG.SAVED_DIR, "best_model.keras"),
            monitor="val_accuracy", save_best_only=True, mode="max", verbose=1
        ),
        EarlyStopping(
            monitor="val_accuracy", patience=CFG.PHASE2_PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-7, verbose=1
        ),
        CSVLogger(os.path.join(CFG.LOGS_DIR, "phase2_log.csv")),
    ]

    print("\n" + "=" * 55)
    print(f"PHASE 2 — Fine-tune | LR={CFG.PHASE2_LR} | Max ep={CFG.PHASE2_EPOCHS}")
    print(f"Top {CFG.UNFREEZE_LAYERS} EfficientNetB4 layers UNFROZEN")
    print("=" * 55)

    h2 = model.fit(
        train_gen,
        epochs=CFG.PHASE2_EPOCHS,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=cb2,
        verbose=1
    )
    p2_best = max(h2.history["val_accuracy"])
    print(f"\nPhase 2 done. Best val accuracy: {p2_best:.4f} ({p2_best*100:.2f}%)")

    # ── Merge + save history ───────────────────────────────────────────
    p1_len = len(h1.history["accuracy"])
    full_history = {
        "accuracy":     h1.history["accuracy"]     + h2.history["accuracy"],
        "val_accuracy": h1.history["val_accuracy"] + h2.history["val_accuracy"],
        "loss":         h1.history["loss"]         + h2.history["loss"],
        "val_loss":     h1.history["val_loss"]     + h2.history["val_loss"],
        "phase1_epochs": p1_len,
        "phase1_best_val_acc": float(p1_best),
        "phase2_best_val_acc": float(p2_best),
    }

    with open(CFG.TRAIN_HISTORY_PKL, "wb") as f:
        pickle.dump(full_history, f)
    print(f"\n  History PKL saved → {os.path.relpath(CFG.TRAIN_HISTORY_PKL, CFG.BASE_DIR)}")

    plot_history(full_history, p1_len)

    # ── Test evaluation ────────────────────────────────────────────────
    print("\nTest set evaluation...")
    test_gen.reset()
    y_prob = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_gen.classes
    acc    = accuracy_score(y_true, y_pred)

    target_names = [f"Grade {g}: {CFG.GRADE_LABELS[g]}" for g in range(5)]
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    print("\n" + report)
    print(f"Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    # ── Save predictions to pickle ─────────────────────────────────────
    predictions = {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy": float(acc),
        "filenames": test_gen.filenames,
    }
    with open(CFG.PREDICTIONS_PKL, "wb") as f:
        pickle.dump(predictions, f)
    print(f"\n  Predictions PKL → {os.path.relpath(CFG.PREDICTIONS_PKL, CFG.BASE_DIR)}")

    # ── Save model ─────────────────────────────────────────────────────
    model.save(keras_path)
    model.save(h5_path)
    print(f"  Keras model → {os.path.relpath(keras_path, CFG.BASE_DIR)}")

    # ── Training summary JSON ──────────────────────────────────────────
    summary = {
        "model": "EfficientNetB4+MixUpCutMix", "pretrained": "ImageNet",
        "oversampling": True, "loss": f"focal_loss_gamma{CFG.FOCAL_GAMMA}",
        "img_size": CFG.IMG_SIZE, "batch_size": CFG.BATCH_SIZE,
        "phase1_epochs": p1_len,
        "phase2_epochs": len(full_history["accuracy"]) - p1_len,
        "unfreeze_layers": CFG.UNFREEZE_LAYERS,
        "test_accuracy": round(float(acc), 4),
        "phase1_best_val_acc": round(float(p1_best), 4),
        "phase2_best_val_acc": round(float(p2_best), 4),
    }
    with open(os.path.join(CFG.OUTPUTS_DIR, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"  Test accuracy : {acc*100:.2f}%")
    print(f"  Model saved   : models/trained_model/best_model.keras")
    print(f"  PKL files     : outputs/*.pkl")
    print("Next: python src/04_evaluate.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
