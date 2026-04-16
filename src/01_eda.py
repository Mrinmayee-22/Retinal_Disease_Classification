"""
src/01_eda.py — Exploratory Data Analysis
Analyses the APTOS 2019 dataset: class distribution, sample images,
image properties, pixel statistics, and class weights.

Saves results to pickle so later scripts load instantly.

    python src/01_eda.py
"""

import os, sys, pickle, json, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")   # no display needed — saves PNGs
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.utils.class_weight import compute_class_weight
from config import CFG


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_cache():
    if os.path.exists(CFG.EDA_STATS_PKL):
        with open(CFG.EDA_STATS_PKL, "rb") as f:
            return pickle.load(f)
    return {}


def save_cache(data: dict):
    os.makedirs(CFG.OUTPUTS_DIR, exist_ok=True)
    with open(CFG.EDA_STATS_PKL, "wb") as f:
        pickle.dump(data, f)
    print(f"  Cached → {os.path.relpath(CFG.EDA_STATS_PKL, CFG.BASE_DIR)}")


# ── Step 1: Load CSV ──────────────────────────────────────────────────────────

def load_dataframe() -> pd.DataFrame:
    df = pd.read_csv(CFG.TRAIN_CSV)
    df["image_path"] = df["id_code"].apply(
        lambda x: os.path.join(CFG.TRAIN_IMG_DIR, x + ".png")
    )
    df["grade_name"]  = df["diagnosis"].map(CFG.GRADE_LABELS)
    df["file_exists"] = df["image_path"].apply(os.path.exists)
    return df


def safe_read_rgb(image_path: str):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


# ── Step 2: Class distribution ────────────────────────────────────────────────

def plot_class_distribution(df: pd.DataFrame):
    counts = df["diagnosis"].value_counts().sort_index()
    pcts   = (counts / len(df) * 100).round(2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("APTOS 2019 — Class Distribution", fontsize=15, fontweight="bold")

    bars = axes[0].bar(
        [f"Grade {i}\n{CFG.GRADE_LABELS[i]}" for i in range(5)],
        counts.values, color=CFG.GRADE_COLORS, edgecolor="white", linewidth=1.5, width=0.6
    )
    for bar, c, p in zip(bars, counts.values, pcts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                     f"{c}\n({p:.1f}%)", ha="center", fontsize=10, fontweight="bold")
    axes[0].set_title("Images per Grade")
    axes[0].set_ylabel("Count")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].grid(axis="y", alpha=0.4)

    axes[1].pie(counts.values, labels=[f"Grade {i}" for i in range(5)],
                colors=CFG.GRADE_COLORS, autopct="%1.1f%%", startangle=140,
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[1].set_title("Proportion by Grade")

    out = os.path.join(CFG.PLOTS_DIR, "01_class_distribution.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.relpath(out, CFG.BASE_DIR)}")
    return dict(counts), dict(pcts)


# ── Step 3: Sample images grid ────────────────────────────────────────────────

def plot_sample_images(df: pd.DataFrame):
    N = 4
    available_df = df[df["file_exists"]].copy()

    fig, axes = plt.subplots(5, N, figsize=(16, 20))
    fig.suptitle("Sample Retinal Fundus Images — All 5 Grades",
                 fontsize=14, fontweight="bold")

    for grade in range(5):
        grade_df = available_df[available_df["diagnosis"] == grade]
        samples = grade_df.sample(
            n=min(N, len(grade_df)), random_state=grade
        ).reset_index(drop=True)

        for col in range(N):
            ax = axes[grade][col]
            if col < len(samples):
                img = safe_read_rgb(samples.loc[col, "image_path"])
                if img is not None:
                    ax.imshow(cv2.resize(img, (224, 224)))
                    if col == 0:
                        ax.set_title(
                            f"Grade {grade}: {CFG.GRADE_LABELS[grade]}", fontsize=11,
                            fontweight="bold", color="white",
                            bbox=dict(facecolor=CFG.GRADE_COLORS[grade],
                                      boxstyle="round,pad=0.3", edgecolor="none")
                        )
                    else:
                        ax.set_title(f"Sample {col+1}", fontsize=9, color="gray")
                else:
                    ax.text(0.5, 0.5, "Unreadable\nimage", ha="center", va="center", fontsize=9)
            ax.axis("off")

    out = os.path.join(CFG.PLOTS_DIR, "02_sample_images.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.relpath(out, CFG.BASE_DIR)}")


# ── Step 4: Image property stats ─────────────────────────────────────────────

def analyse_image_properties(df: pd.DataFrame) -> dict:
    sample = df[df["file_exists"]].sample(n=min(200, int(df["file_exists"].sum())), random_state=CFG.SEED)
    heights, widths, sizes_kb = [], [], []

    for _, row in sample.iterrows():
        img = cv2.imread(row["image_path"])
        if img is not None:
            h, w = img.shape[:2]
            heights.append(h)
            widths.append(w)
            sizes_kb.append(os.path.getsize(row["image_path"]) / 1024)

    if not widths or not heights or not sizes_kb:
        raise RuntimeError("No readable images found for image property analysis.")

    stats = {
        "width_min": int(min(widths)),   "width_max": int(max(widths)),
        "width_mean": float(np.mean(widths)),
        "height_min": int(min(heights)), "height_max": int(max(heights)),
        "height_mean": float(np.mean(heights)),
        "size_kb_mean": float(np.mean(sizes_kb))
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Image Property Distributions (n=200 sample)", fontsize=13, fontweight="bold")

    for ax, data, label, color in zip(
        axes, [widths, heights, sizes_kb],
        ["Width (px)", "Height (px)", "File Size (KB)"],
        ["#3498db", "#2ecc71", "#e67e22"]
    ):
        ax.hist(data, bins=30, color=color, edgecolor="white", linewidth=0.5)
        ax.axvline(np.mean(data), color="red", ls="--", lw=1.5,
                   label=f"Mean: {np.mean(data):.0f}")
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    out = os.path.join(CFG.PLOTS_DIR, "03_image_properties.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.relpath(out, CFG.BASE_DIR)}")
    return stats


# ── Step 5: Class weights ─────────────────────────────────────────────────────

def compute_and_save_class_weights(df: pd.DataFrame) -> dict:
    df = df[df["file_exists"]].copy()
    classes = np.array([0, 1, 2, 3, 4])
    raw_w   = compute_class_weight("balanced", classes=classes, y=df["diagnosis"].values)
    base_w  = dict(zip(range(5), raw_w))

    # Amplify minority weights
    max_w   = max(base_w.values())
    scaled  = {k: v * (1.0 + v / max_w) for k, v in base_w.items()}

    # Save as pickle
    payload = {"raw": base_w, "scaled": scaled}
    with open(CFG.CLASS_WEIGHTS_PKL, "wb") as f:
        pickle.dump(payload, f)

    # Also save JSON for readability
    with open(os.path.join(CFG.OUTPUTS_DIR, "class_weights.json"), "w") as f:
        json.dump({str(k): v for k, v in base_w.items()}, f, indent=2)

    print(f"  Cached → {os.path.relpath(CFG.CLASS_WEIGHTS_PKL, CFG.BASE_DIR)}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Class Imbalance Analysis", fontsize=13, fontweight="bold")
    grade_names = [f"Grade {i}\n{CFG.GRADE_LABELS[i]}" for i in range(5)]

    for ax, weights, title in zip(
        axes, [base_w, scaled], ["Class Weights (balanced)", "Scaled Weights (amplified)"]
    ):
        vals = [weights[i] for i in range(5)]
        bars = ax.bar(grade_names, vals, color=CFG.GRADE_COLORS, edgecolor="white",
                      linewidth=1.5, width=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
        ax.axhline(1.0, color="gray", ls="--", lw=1, alpha=0.7)
        ax.set_title(title)
        ax.set_ylabel("Weight")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.4)

    out = os.path.join(CFG.PLOTS_DIR, "04_class_weights.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.relpath(out, CFG.BASE_DIR)}")
    return payload


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("STEP 01 — EDA & Class Analysis")
    print("=" * 55)

    # Check if already cached
    cache = load_cache()
    if cache:
        print(f"\nCache found at: {os.path.relpath(CFG.EDA_STATS_PKL, CFG.BASE_DIR)}")
        print("Reusing cached EDA stats. Delete the .pkl to rerun.\n")

    print("\nLoading dataset...")
    df = load_dataframe()
    print(f"  Total images : {len(df)}")
    print(f"  All files OK : {df['file_exists'].all()}")
    print(f"  Existing files used for image analysis: {int(df['file_exists'].sum())}")
    missing = df[~df["file_exists"]]
    if len(missing) > 0:
        print(f"  Missing files: {list(missing['id_code'].values[:5])}")

    grade_counts = df["diagnosis"].value_counts().sort_index()
    print("\nClass distribution:")
    for g in range(5):
        bar = "█" * int(grade_counts[g] / 50)
        print(f"  Grade {g} ({CFG.GRADE_LABELS[g]:>14}): {grade_counts[g]:>4}  {bar}")

    if "distribution" not in cache:
        print("\nPlotting class distribution...")
        counts_d, pcts_d = plot_class_distribution(df)
        cache["distribution"] = {"counts": counts_d, "pcts": pcts_d}
        save_cache(cache)

    if "sample_images" not in cache:
        print("\nPlotting sample images...")
        plot_sample_images(df)
        cache["sample_images"] = True
        save_cache(cache)

    if "image_stats" not in cache:
        print("\nAnalysing image properties (sampling 200 images)...")
        stats = analyse_image_properties(df)
        cache["image_stats"] = stats
        save_cache(cache)
        print(f"  Width : {stats['width_min']}–{stats['width_max']}px  (mean {stats['width_mean']:.0f}px)")
        print(f"  Height: {stats['height_min']}–{stats['height_max']}px  (mean {stats['height_mean']:.0f}px)")
    else:
        s = cache["image_stats"]
        print(f"\nImage stats (cached): width mean={s['width_mean']:.0f}px  height mean={s['height_mean']:.0f}px")

    print("\nComputing class weights...")
    weights = compute_and_save_class_weights(df)
    print("  Scaled weights:")
    for g in range(5):
        print(f"    Grade {g}: {weights['scaled'][g]:.4f}")

    print("\n" + "=" * 55)
    print("EDA complete. All plots → outputs/plots/")
    print(f"PKL cache   → {os.path.relpath(CFG.EDA_STATS_PKL, CFG.BASE_DIR)}")
    print("Next: python src/02_preprocess.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
