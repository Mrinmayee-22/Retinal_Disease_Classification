"""
src/setup_project.py
Run this FIRST before anything else.
Creates all required folders and validates the dataset is in place.

    python src/setup_project.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CFG


def create_folders():
    folders = [
        CFG.RAW_DIR,
        CFG.TRAIN_IMG_DIR,
        os.path.join(CFG.RAW_DIR, "test_images"),
        CFG.SAVED_DIR,
        CFG.CKPT_DIR,
        CFG.PLOTS_DIR,
        CFG.CM_DIR,
        CFG.GRADCAM_DIR,
        CFG.LOGS_DIR,
        CFG.ENSEMBLE_DIR,
        CFG.CYCLEGAN_DIR,
        CFG.STYLEGAN_DIR,
        os.path.join(CFG.PROCESSED_DIR, "train"),
        os.path.join(CFG.PROCESSED_DIR, "validation"),
        os.path.join(CFG.PROCESSED_DIR, "test"),
    ]
    for grade in range(5):
        for split in ["train", "validation", "test"]:
            folders.append(os.path.join(CFG.PROCESSED_DIR, split, str(grade)))
        folders.append(os.path.join(CFG.CYCLEGAN_DIR, str(grade)))
        folders.append(os.path.join(CFG.STYLEGAN_DIR, str(grade)))

    print("Creating project folders...\n")
    for f in folders:
        os.makedirs(f, exist_ok=True)
        print(f"  OK  {os.path.relpath(f, CFG.BASE_DIR)}")

    # __init__.py for importable packages
    for pkg in ["src", "utils", "app"]:
        p = os.path.join(CFG.BASE_DIR, pkg, "__init__.py")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            open(p, "w").close()

    print("\nAll folders created.")


def validate_dataset():
    print("\nValidating dataset...")
    ok = True

    if not os.path.exists(CFG.TRAIN_CSV):
        print(f"  MISS  data/raw/train.csv")
        ok = False
    else:
        import pandas as pd
        df = pd.read_csv(CFG.TRAIN_CSV)
        print(f"  OK    data/raw/train.csv  ({len(df)} rows)")

    if os.path.isdir(CFG.TRAIN_IMG_DIR):
        pngs = [f for f in os.listdir(CFG.TRAIN_IMG_DIR) if f.endswith(".png")]
        if pngs:
            print(f"  OK    data/raw/train_images/  ({len(pngs)} PNG files)")
        else:
            print(f"  MISS  data/raw/train_images/  (no PNG files found)")
            ok = False
    else:
        print(f"  MISS  data/raw/train_images/  (folder not found)")
        ok = False

    if not ok:
        print("\n  Download APTOS 2019 dataset from Kaggle — see README.md")
    else:
        print("\n  Dataset ready.")

    return ok


if __name__ == "__main__":
    create_folders()
    validate_dataset()
    print("\nSetup complete. Next: python src/01_eda.py")
