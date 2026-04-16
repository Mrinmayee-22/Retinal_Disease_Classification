"""
src/02_preprocess.py — Preprocessing Pipeline
Resizes images, applies CLAHE contrast enhancement, splits dataset
into train/val/test with oversampling for minority classes.

Saves the split DataFrames to pickle so train.py loads instantly.

    python src/02_preprocess.py
"""

import os, sys, pickle, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from config import CFG


# ── CLAHE preprocessing ───────────────────────────────────────────────────────

def preprocess_image(path: str, img_size: int = 224, clahe: bool = True) -> np.ndarray:
    """
    Load, resize, and optionally apply CLAHE to a retinal fundus image.

    CLAHE (Contrast Limited Adaptive Histogram Equalization) is applied on
    the L channel of LAB colour space — it boosts local contrast without
    amplifying noise, making microaneurysms and exudates more visible.

    Returns: RGB uint8 array (img_size, img_size, 3)
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")

    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LANCZOS4)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if clahe:
        cl  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        img = cv2.cvtColor(cv2.merge([cl.apply(l), a, b]), cv2.COLOR_LAB2RGB)

    return img


def safe_read_rgb(path: str):
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ── Build oversampled DataFrame ────────────────────────────────────────────────

def build_oversampled_df(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Repeat minority class rows until all grades have equal sample count."""
    max_n  = df["diagnosis"].value_counts().max()
    parts  = []
    for grade in range(5):
        gdf     = df[df["diagnosis"] == grade].copy()
        repeats = int(np.ceil(max_n / len(gdf)))
        gdf     = pd.concat([gdf] * repeats, ignore_index=True)
        gdf     = gdf.sample(max_n, random_state=CFG.SEED)
        parts.append(gdf)
    balanced = pd.concat(parts).sample(frac=1, random_state=CFG.SEED).reset_index(drop=True)
    return balanced


# ── Copy processed images ─────────────────────────────────────────────────────

def copy_split(df: pd.DataFrame, split_name: str):
    """Preprocess each image and copy to data/processed/<split>/<grade>/"""
    errors = []
    unique_df = df.drop_duplicates("id_code")
    if "image_path" in unique_df.columns:
        unique_df = unique_df[unique_df["image_path"].apply(os.path.exists)]

    for _, row in tqdm(unique_df.iterrows(),
                       total=len(unique_df),
                       desc=f"  Processing {split_name}"):
        dest_dir  = os.path.join(CFG.PROCESSED_DIR, split_name, str(row["diagnosis"]))
        dest_path = os.path.join(dest_dir, row["id_code"] + ".png")
        os.makedirs(dest_dir, exist_ok=True)

        if os.path.exists(dest_path):
            continue
        try:
            img = preprocess_image(row["image_path"], CFG.IMG_SIZE, clahe=True)
            cv2.imwrite(dest_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        except Exception as e:
            errors.append((row["id_code"], str(e)))

    if errors:
        print(f"  {len(errors)} errors during {split_name} processing")


# ── Visualise CLAHE effect ────────────────────────────────────────────────────

def plot_clahe_comparison(df: pd.DataFrame):
    df = df[df["image_path"].apply(os.path.exists)].copy()

    fig, axes = plt.subplots(5, 2, figsize=(10, 22))
    fig.suptitle("CLAHE Enhancement — Original vs Enhanced", fontsize=13, fontweight="bold")

    for grade in range(5):
        gdf = df[df["diagnosis"] == grade]
        if len(gdf) == 0:
            for col in [0, 1]:
                axes[grade][col].text(0.5, 0.5, "No image\navailable", ha="center", va="center", fontsize=10)
                axes[grade][col].axis("off")
            continue

        row  = gdf.sample(1, random_state=grade).iloc[0]
        path = row["image_path"]
        rgb = safe_read_rgb(path)

        if rgb is None:
            for col in [0, 1]:
                axes[grade][col].text(0.5, 0.5, "Unreadable\nimage", ha="center", va="center", fontsize=10)
                axes[grade][col].axis("off")
            continue

        orig = cv2.resize(rgb, (224, 224))
        enh  = preprocess_image(path, 224, clahe=True)

        axes[grade][0].imshow(orig)
        axes[grade][0].axis("off")
        axes[grade][0].set_title(
            f"Grade {grade} — Original", fontsize=11, color="white",
            bbox=dict(facecolor=CFG.GRADE_COLORS[grade], boxstyle="round,pad=0.3", edgecolor="none")
        )
        axes[grade][1].imshow(enh)
        axes[grade][1].axis("off")
        axes[grade][1].set_title(
            f"Grade {grade} — CLAHE", fontsize=11, color="white",
            bbox=dict(facecolor=CFG.GRADE_COLORS[grade], boxstyle="round,pad=0.3", edgecolor="none")
        )

    out = os.path.join(CFG.PLOTS_DIR, "05_clahe_comparison.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.relpath(out, CFG.BASE_DIR)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("STEP 02 — Preprocessing & Dataset Split")
    print("=" * 55)

    # ── Check if split already cached ─────────────────────────────────
    if os.path.exists(CFG.SPLIT_PKL):
        print(f"\nSplit cache found: {os.path.relpath(CFG.SPLIT_PKL, CFG.BASE_DIR)}")
        with open(CFG.SPLIT_PKL, "rb") as f:
            splits = pickle.load(f)
        train_df = splits["train"]
        val_df   = splits["val"]
        test_df  = splits["test"]
        print(f"  Train (oversampled) : {len(train_df)}")
        print(f"  Val                 : {len(val_df)}")
        print(f"  Test                : {len(test_df)}")
        print("Reusing cached split. Delete the .pkl to re-split.\n")
    else:
        # ── Load CSV & split ───────────────────────────────────────────
        df = pd.read_csv(CFG.TRAIN_CSV)
        df["image_path"] = df["id_code"].apply(
            lambda x: os.path.join(CFG.TRAIN_IMG_DIR, x + ".png")
        )
        df["file_exists"] = df["image_path"].apply(os.path.exists)

        if not df["file_exists"].all():
            missing_count = int((~df["file_exists"]).sum())
            print(f"\nWarning: {missing_count} images are missing and will be skipped.")
        df = df[df["file_exists"]].drop(columns=["file_exists"]).reset_index(drop=True)

        if len(df) == 0:
            raise RuntimeError("No valid images found in data/raw/train_images.")

        class_counts = df["diagnosis"].value_counts()
        low_classes = [int(k) for k, v in class_counts.items() if v < 2]
        if low_classes:
            raise RuntimeError(
                f"Not enough images to stratify classes {low_classes}. Add more images before step 2."
            )

        raw_train, temp = train_test_split(
            df, test_size=(CFG.VAL_RATIO + CFG.TEST_RATIO),
            stratify=df["diagnosis"], random_state=CFG.SEED
        )
        val_df, test_df = train_test_split(
            temp, test_size=CFG.TEST_RATIO / (CFG.VAL_RATIO + CFG.TEST_RATIO),
            stratify=temp["diagnosis"], random_state=CFG.SEED
        )
        train_df = build_oversampled_df(raw_train.reset_index(drop=True), "train")

        print(f"\nSplit sizes:")
        print(f"  Raw train            : {len(raw_train)}")
        print(f"  Train (oversampled)  : {len(train_df)}")
        print(f"  Val                  : {len(val_df)}")
        print(f"  Test                 : {len(test_df)}")

        # ── Save split to pickle ───────────────────────────────────────
        splits = {
            "train": train_df.reset_index(drop=True),
            "val":   val_df.reset_index(drop=True),
            "test":  test_df.reset_index(drop=True),
        }
        with open(CFG.SPLIT_PKL, "wb") as f:
            pickle.dump(splits, f)
        print(f"\n  PKL saved → {os.path.relpath(CFG.SPLIT_PKL, CFG.BASE_DIR)}")

    # ── Check if images already processed ─────────────────────────────
    train_processed = os.path.join(CFG.PROCESSED_DIR, "train", "0")
    already_done = os.path.isdir(train_processed) and len(os.listdir(train_processed)) > 10

    if already_done:
        print("\nProcessed images already exist — skipping image copy.")
        print("Delete data/processed/ to reprocess.")
    else:
        print("\nCLAHE comparison plot...")
        df_full = pd.read_csv(CFG.TRAIN_CSV)
        df_full["image_path"] = df_full["id_code"].apply(
            lambda x: os.path.join(CFG.TRAIN_IMG_DIR, x + ".png")
        )
        plot_clahe_comparison(df_full)

        print("\nProcessing and copying images (this takes 5–15 min)...")
        with open(CFG.SPLIT_PKL, "rb") as f:
            s = pickle.load(f)
        copy_split(s["train"], "train")
        copy_split(s["val"],   "validation")
        copy_split(s["test"],  "test")

    # ── Verify counts ──────────────────────────────────────────────────
    print("\nVerification:")
    for split in ["train", "validation", "test"]:
        total = 0
        for g in range(5):
            folder = os.path.join(CFG.PROCESSED_DIR, split, str(g))
            n = len([f for f in os.listdir(folder) if f.endswith(".png")]) \
                if os.path.isdir(folder) else 0
            total += n
        print(f"  {split:12}: {total} images in processed/")

    print("\n" + "=" * 55)
    print("Preprocessing complete.")
    print(f"PKL split cache → {os.path.relpath(CFG.SPLIT_PKL, CFG.BASE_DIR)}")
    print("Next: python src/03_train.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
