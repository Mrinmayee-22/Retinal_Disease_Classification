"""
src/02c_stylegan_generate.py
Orchestrate StyleGAN/transformer-based synthetic generation via an external command.

Run manually:
    python src/02c_stylegan_generate.py

Configure command template in config.py:
    CFG.STYLEGAN_GENERATE_COMMAND

Template placeholders:
    {grade}   -> target grade id
    {count}   -> number of images to generate
    {out_dir} -> output folder for that grade
    {seed}    -> deterministic seed for that grade
"""

import os
import sys
import subprocess
import glob
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from config import CFG


def count_images(folder: str) -> int:
    files = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        files.extend(glob.glob(os.path.join(folder, ext)))
    return len(files)


def run_generation_command(grade: int, count: int, out_dir: str, seed: int) -> bool:
    cmd_template = (CFG.STYLEGAN_GENERATE_COMMAND or "").strip()
    if not cmd_template:
        print("STYLEGAN_GENERATE_COMMAND is empty in config.py")
        print("Skipping command execution. Add your StyleGAN/transformer generator command template.")
        return False

    cmd = cmd_template.format(grade=grade, count=count, out_dir=out_dir, seed=seed)
    print(f"  Executing command for grade {grade}:")
    print(f"    {cmd}")

    try:
        result = subprocess.run(cmd, shell=True, check=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as exc:
        print(f"  Command failed for grade {grade} with exit code {exc.returncode}")
        return False


def main():
    print("=" * 60)
    print("STEP 02C — StyleGAN Synthetic Data Orchestration")
    print("=" * 60)

    if not CFG.USE_STYLEGAN_AUG:
        print("StyleGAN augmentation disabled in config.py (USE_STYLEGAN_AUG=False)")
        return

    os.makedirs(CFG.STYLEGAN_DIR, exist_ok=True)

    total_new = 0
    for grade in CFG.STYLEGAN_TARGET_GRADES:
        grade = int(grade)
        out_dir = os.path.join(CFG.STYLEGAN_DIR, str(grade))
        os.makedirs(out_dir, exist_ok=True)

        before = count_images(out_dir)
        target_total = int(CFG.STYLEGAN_GEN_PER_GRADE)
        needed = max(0, target_total - before)

        if needed == 0:
            print(f"Grade {grade}: already has {before} images (target {target_total}), skipping.")
            continue

        ok = run_generation_command(
            grade=grade,
            count=needed,
            out_dir=out_dir,
            seed=int(CFG.SEED) + grade,
        )

        after = count_images(out_dir)
        produced = max(0, after - before)
        total_new += produced

        if ok:
            print(f"Grade {grade}: produced {produced}, total now {after}")
        else:
            print(f"Grade {grade}: command did not complete successfully; total now {after}")

    print("\n" + "=" * 60)
    print("StyleGAN orchestration complete.")
    print(f"New synthetic images added: {total_new}")
    print(f"StyleGAN folder: {os.path.relpath(CFG.STYLEGAN_DIR, CFG.BASE_DIR)}")
    print("Next: python src/03_train.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
