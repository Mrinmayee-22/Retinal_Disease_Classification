"""
config.py — Central configuration for the entire project.
All paths, hyperparameters, and constants live here.
Import this in every script: from config import CFG
"""

import os

class CFG:
    # ── Paths ──────────────────────────────────────────────────────────
    BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR      = os.path.join(BASE_DIR, "data")
    RAW_DIR       = os.path.join(DATA_DIR, "raw")
    PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
    TRAIN_IMG_DIR = os.path.join(RAW_DIR,  "train_images")
    TRAIN_CSV     = os.path.join(RAW_DIR,  "train.csv")

    MODELS_DIR    = os.path.join(BASE_DIR, "models")
    SAVED_DIR     = os.path.join(MODELS_DIR, "trained_model")
    CKPT_DIR      = os.path.join(MODELS_DIR, "checkpoints")

    OUTPUTS_DIR   = os.path.join(BASE_DIR, "outputs")
    PLOTS_DIR     = os.path.join(OUTPUTS_DIR, "plots")
    CM_DIR        = os.path.join(OUTPUTS_DIR, "confusion_matrix")
    GRADCAM_DIR   = os.path.join(OUTPUTS_DIR, "gradcam_results")
    LOGS_DIR      = os.path.join(OUTPUTS_DIR, "logs")

    # ── Pickle / cache files ───────────────────────────────────────────
    # These save intermediate results so you never rerun from scratch
    SPLIT_PKL         = os.path.join(OUTPUTS_DIR, "train_val_test_split.pkl")
    CLASS_WEIGHTS_PKL = os.path.join(OUTPUTS_DIR, "class_weights.pkl")
    EDA_STATS_PKL     = os.path.join(OUTPUTS_DIR, "eda_stats.pkl")
    TRAIN_HISTORY_PKL = os.path.join(OUTPUTS_DIR, "training_history.pkl")
    PREDICTIONS_PKL   = os.path.join(OUTPUTS_DIR, "test_predictions.pkl")

    # ── Image settings ─────────────────────────────────────────────────
    IMG_SIZE   = 384
    BATCH_SIZE = 8        # smaller batch helps at higher resolution

    # ── Model ──────────────────────────────────────────────────────────
    NUM_CLASSES    = 5
    DROPOUT_1      = 0.5
    DROPOUT_2      = 0.4
    DENSE_1        = 768
    DENSE_2        = 384

    # ── Training Phase 1 (head only) ──────────────────────────────────
    PHASE1_LR      = 5e-4
    PHASE1_EPOCHS  = 15
    PHASE1_PATIENCE = 6

    # ── Training Phase 2 (fine-tune) ──────────────────────────────────
    PHASE2_LR      = 1e-5
    PHASE2_EPOCHS  = 30
    PHASE2_PATIENCE = 9
    UNFREEZE_LAYERS = 50   # how many top EfficientNet layers to unfreeze

    # ── Ordinal loss ──────────────────────────────────────────────────
    ORDINAL_LAMBDA = 0.15

    # ── Evaluation ────────────────────────────────────────────────────
    USE_TTA_EVAL = True
    USE_ENSEMBLE_EVAL = True
    ENSEMBLE_DIR = os.path.join(MODELS_DIR, "ensemble")

    # ── Data split ─────────────────────────────────────────────────────
    VAL_RATIO  = 0.15
    TEST_RATIO = 0.15
    SEED       = 42

    # ── Focal loss ─────────────────────────────────────────────────────
    FOCAL_GAMMA = 2.0

    # ── Batch augmentation ────────────────────────────────────────────
    USE_MIXUP = True
    USE_CUTMIX = True
    MIXUP_ALPHA = 0.2
    CUTMIX_ALPHA = 1.0
    MIX_AUG_PROB = 0.8

    # ── Optional CycleGAN synthetic augmentation ──────────────────────
    # If enabled, training will append synthetic images from:
    # data/synthetic/cyclegan/<grade>/*.{png,jpg,jpeg}
    USE_CYCLEGAN_AUG = True
    CYCLEGAN_DIR = os.path.join(DATA_DIR, "synthetic", "cyclegan")
    CYCLEGAN_MAX_PER_CLASS = 200
    CYCLEGAN_SOURCE_GRADE = 0
    CYCLEGAN_TARGET_GRADES = [1, 3, 4]
    CYCLEGAN_IMG_SIZE = 128
    CYCLEGAN_BATCH_SIZE = 2
    CYCLEGAN_EPOCHS = 8
    CYCLEGAN_GEN_PER_GRADE = 250
    CYCLEGAN_LAMBDA_CYCLE = 10.0

    # ── Optional StyleGAN synthetic augmentation ─────────────────────
    # Place StyleGAN outputs in: data/synthetic/stylegan/<grade>/*.{png,jpg,jpeg}
    USE_STYLEGAN_AUG = True
    STYLEGAN_DIR = os.path.join(DATA_DIR, "synthetic", "stylegan")
    STYLEGAN_MAX_PER_CLASS = 250
    STYLEGAN_TARGET_GRADES = [1, 3, 4]
    STYLEGAN_GEN_PER_GRADE = 250
    # Optional external command template for generation.
    # Supported placeholders: {grade}, {count}, {out_dir}, {seed}
    STYLEGAN_GENERATE_COMMAND = ""

    # ── Labels ─────────────────────────────────────────────────────────
    GRADE_LABELS = {
        0: "No DR",
        1: "Mild",
        2: "Moderate",
        3: "Severe",
        4: "Proliferative DR"
    }
    GRADE_COLORS = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#8e44ad"]
    GRADE_DESCRIPTIONS = {
        0: "No signs of diabetic retinopathy. Retina appears healthy.",
        1: "Mild — microaneurysms present (tiny balloon swellings in blood vessels).",
        2: "Moderate — more blood vessels blocked; bleeding and exudates visible.",
        3: "Severe — many blocked vessels; retina deprived of blood supply.",
        4: "Proliferative DR — new abnormal vessels growing; high risk of blindness."
    }
