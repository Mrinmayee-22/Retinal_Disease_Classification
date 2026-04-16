"""
run.py — Single entry point for the entire pipeline.
Runs all 4 steps in order, skipping any that are already cached.

    python run.py              # full pipeline
    python run.py --step 3     # run only step 3 (training)
    python run.py --step 4     # run only step 4 (evaluation)
    python run.py --fresh      # clear all caches and rerun everything
"""

import os, sys, argparse, shutil, subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CFG


def clear_caches():
    pkls = [CFG.EDA_STATS_PKL, CFG.SPLIT_PKL,
            CFG.CLASS_WEIGHTS_PKL, CFG.TRAIN_HISTORY_PKL, CFG.PREDICTIONS_PKL]
    for p in pkls:
        if os.path.exists(p):
            os.remove(p)
            print(f"  Removed: {os.path.relpath(p, CFG.BASE_DIR)}")

    model_paths = [
        os.path.join(CFG.SAVED_DIR, "saved_model"),
        os.path.join(CFG.SAVED_DIR, "best_model.keras"),
        os.path.join(CFG.SAVED_DIR, "best_model.h5"),
    ]
    for model_path in model_paths:
        if os.path.isdir(model_path):
            shutil.rmtree(model_path)
            print(f"  Removed: {os.path.relpath(model_path, CFG.BASE_DIR)}/")
        elif os.path.isfile(model_path):
            os.remove(model_path)
            print(f"  Removed: {os.path.relpath(model_path, CFG.BASE_DIR)}")

    for synth_root in [CFG.CYCLEGAN_DIR, CFG.STYLEGAN_DIR]:
        if not os.path.isdir(synth_root):
            continue
        for g in range(5):
            gdir = os.path.join(synth_root, str(g))
            if not os.path.isdir(gdir):
                continue
            removed = 0
            for name in os.listdir(gdir):
                p = os.path.join(gdir, name)
                if os.path.isfile(p):
                    os.remove(p)
                    removed += 1
            if removed > 0:
                print(f"  Removed: {removed} synthetic files from {os.path.relpath(gdir, CFG.BASE_DIR)}")

    print("Caches cleared. Starting fresh.\n")


def clear_training_artifacts():
    targets = [
        CFG.TRAIN_HISTORY_PKL,
        CFG.PREDICTIONS_PKL,
        os.path.join(CFG.SAVED_DIR, "saved_model"),
        os.path.join(CFG.SAVED_DIR, "best_model.keras"),
        os.path.join(CFG.SAVED_DIR, "best_model.h5"),
    ]
    for target in targets:
        if os.path.isdir(target):
            shutil.rmtree(target)
            print(f"  Removed: {os.path.relpath(target, CFG.BASE_DIR)}/")
        elif os.path.isfile(target):
            os.remove(target)
            print(f"  Removed: {os.path.relpath(target, CFG.BASE_DIR)}")
    print("Training artifacts cleared. Re-running step 3.\n")


def run_step(n: int):
    scripts = {
        0: "src/setup_project.py",
        1: "src/01_eda.py",
        2: "src/02_preprocess.py",
        25: "src/02b_cyclegan_generate.py",
        26: "src/02c_stylegan_generate.py",
        3: "src/03_train.py",
        4: "src/04_evaluate.py",
    }
    script = os.path.join(CFG.BASE_DIR, scripts[n])
    print(f"\n{'='*60}")
    print(f"  Running: {scripts[n]}")
    print(f"{'='*60}\n")
    try:
        # Use subprocess with argument list so Windows paths with spaces work correctly.
        result = subprocess.run([sys.executable, script], check=True)
    except subprocess.CalledProcessError as exc:
        print(f"\nERROR: {scripts[n]} failed with exit code {exc.returncode}")
        sys.exit(exc.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retinal DR Classification Pipeline")
    parser.add_argument("--step", type=int, choices=[0, 1, 2, 3, 4],
                        help="Run only this step (0=setup, 1=eda, 2=preprocess, 3=train, 4=eval)")
    parser.add_argument("--fresh", action="store_true",
                        help="Clear all PKL caches and retrain from scratch")
    parser.add_argument("--retrain", action="store_true",
                        help="Clear only training artifacts and rerun step 3")
    parser.add_argument("--cyclegan", action="store_true",
                        help="Run CycleGAN synthetic generation before training")
    parser.add_argument("--stylegan", action="store_true",
                        help="Run StyleGAN synthetic orchestration before training")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  RETINAL DISEASE CLASSIFICATION PIPELINE")
    print("="*60)
    print(f"  Base dir : {CFG.BASE_DIR}")
    print(f"  IMG size : {CFG.IMG_SIZE}")
    print(f"  Batch    : {CFG.BATCH_SIZE}")

    if args.fresh:
        print("\nClearing all caches...")
        clear_caches()

    if args.retrain:
        print("\nClearing training artifacts...")
        clear_training_artifacts()

    if args.step is not None:
        if args.step == 3 and args.cyclegan:
            run_step(25)
        if args.step == 3 and args.stylegan:
            run_step(26)
        run_step(args.step)
    else:
        steps = [0, 1, 2, 3, 4]
        if args.retrain:
            steps = [3]
        if args.cyclegan and args.stylegan:
            steps = [0, 1, 2, 25, 26, 3, 4]
        elif args.cyclegan:
            steps = [0, 1, 2, 25, 3, 4]
        elif args.stylegan:
            steps = [0, 1, 2, 26, 3, 4]
        for step in steps:
            run_step(step)

    print("\n" + "="*60)
    print("  PIPELINE COMPLETE")
    print("="*60)
    print("  Launch the app:")
    print("    streamlit run app/streamlit_app.py")
    print("="*60 + "\n")
