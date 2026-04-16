"""
src/02b_cyclegan_generate.py
Train a lightweight CycleGAN (per target minority grade) and generate synthetic
fundus images into data/synthetic/cyclegan/<grade>/.

Run manually:
    python src/02b_cyclegan_generate.py
"""

import os
import sys
import random
import warnings
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import tensorflow as tf
from tqdm import tqdm

from config import CFG


SEED = CFG.SEED
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def list_grade_images(grade: int):
    folder = os.path.join(CFG.PROCESSED_DIR, "train", str(grade))
    files = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


def decode_img(path):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, [CFG.CYCLEGAN_IMG_SIZE, CFG.CYCLEGAN_IMG_SIZE])
    img = tf.cast(img, tf.float32) / 127.5 - 1.0
    return img


def make_dataset(paths):
    ds = tf.data.Dataset.from_tensor_slices(paths)
    ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode_img, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(CFG.CYCLEGAN_BATCH_SIZE, drop_remainder=True)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def downsample(filters, size, apply_norm=True):
    initializer = tf.random_normal_initializer(0.0, 0.02)
    result = tf.keras.Sequential()
    result.add(
        tf.keras.layers.Conv2D(
            filters,
            size,
            strides=2,
            padding="same",
            kernel_initializer=initializer,
            use_bias=not apply_norm,
        )
    )
    if apply_norm:
        result.add(tf.keras.layers.BatchNormalization())
    result.add(tf.keras.layers.LeakyReLU())
    return result


def upsample(filters, size, apply_dropout=False):
    initializer = tf.random_normal_initializer(0.0, 0.02)
    result = tf.keras.Sequential()
    result.add(
        tf.keras.layers.Conv2DTranspose(
            filters,
            size,
            strides=2,
            padding="same",
            kernel_initializer=initializer,
            use_bias=False,
        )
    )
    result.add(tf.keras.layers.BatchNormalization())
    if apply_dropout:
        result.add(tf.keras.layers.Dropout(0.5))
    result.add(tf.keras.layers.ReLU())
    return result


def build_generator():
    inputs = tf.keras.layers.Input(shape=[CFG.CYCLEGAN_IMG_SIZE, CFG.CYCLEGAN_IMG_SIZE, 3])

    down_stack = [
        downsample(64, 4, apply_norm=False),
        downsample(128, 4),
        downsample(256, 4),
        downsample(512, 4),
    ]

    up_stack = [
        upsample(256, 4, apply_dropout=True),
        upsample(128, 4),
        upsample(64, 4),
    ]

    initializer = tf.random_normal_initializer(0.0, 0.02)
    last = tf.keras.layers.Conv2DTranspose(
        3, 4, strides=2, padding="same", kernel_initializer=initializer, activation="tanh"
    )

    x = inputs
    skips = []
    for down in down_stack:
        x = down(x)
        skips.append(x)

    skips = reversed(skips[:-1])
    for up, skip in zip(up_stack, skips):
        x = up(x)
        x = tf.keras.layers.Concatenate()([x, skip])

    x = last(x)
    return tf.keras.Model(inputs=inputs, outputs=x)


def build_discriminator():
    initializer = tf.random_normal_initializer(0.0, 0.02)
    inp = tf.keras.layers.Input(shape=[CFG.CYCLEGAN_IMG_SIZE, CFG.CYCLEGAN_IMG_SIZE, 3], name="input_image")

    x = downsample(64, 4, apply_norm=False)(inp)
    x = downsample(128, 4)(x)
    x = downsample(256, 4)(x)

    x = tf.keras.layers.ZeroPadding2D()(x)
    x = tf.keras.layers.Conv2D(512, 4, strides=1, kernel_initializer=initializer, use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU()(x)

    x = tf.keras.layers.ZeroPadding2D()(x)
    x = tf.keras.layers.Conv2D(1, 4, strides=1, kernel_initializer=initializer)(x)

    return tf.keras.Model(inputs=inp, outputs=x)


loss_obj = tf.keras.losses.BinaryCrossentropy(from_logits=True)


def discriminator_loss(real, generated):
    real_loss = loss_obj(tf.ones_like(real), real)
    generated_loss = loss_obj(tf.zeros_like(generated), generated)
    return (real_loss + generated_loss) * 0.5


def generator_loss(generated):
    return loss_obj(tf.ones_like(generated), generated)


def calc_cycle_loss(real_image, cycled_image):
    return CFG.CYCLEGAN_LAMBDA_CYCLE * tf.reduce_mean(tf.abs(real_image - cycled_image))


def identity_loss(real_image, same_image):
    return 0.5 * CFG.CYCLEGAN_LAMBDA_CYCLE * tf.reduce_mean(tf.abs(real_image - same_image))


def make_train_step(gen_g, gen_f, disc_x, disc_y, g_opt, f_opt, dx_opt, dy_opt):
    @tf.function
    def train_step(real_x, real_y):
        with tf.GradientTape(persistent=True) as tape:
            fake_y = gen_g(real_x, training=True)
            cycled_x = gen_f(fake_y, training=True)

            fake_x = gen_f(real_y, training=True)
            cycled_y = gen_g(fake_x, training=True)

            same_x = gen_f(real_x, training=True)
            same_y = gen_g(real_y, training=True)

            disc_real_x = disc_x(real_x, training=True)
            disc_real_y = disc_y(real_y, training=True)

            disc_fake_x = disc_x(fake_x, training=True)
            disc_fake_y = disc_y(fake_y, training=True)

            gen_g_loss = generator_loss(disc_fake_y)
            gen_f_loss = generator_loss(disc_fake_x)

            total_cycle_loss = calc_cycle_loss(real_x, cycled_x) + calc_cycle_loss(real_y, cycled_y)

            total_gen_g_loss = gen_g_loss + total_cycle_loss + identity_loss(real_y, same_y)
            total_gen_f_loss = gen_f_loss + total_cycle_loss + identity_loss(real_x, same_x)

            disc_x_loss = discriminator_loss(disc_real_x, disc_fake_x)
            disc_y_loss = discriminator_loss(disc_real_y, disc_fake_y)

        g_grads = tape.gradient(total_gen_g_loss, gen_g.trainable_variables)
        f_grads = tape.gradient(total_gen_f_loss, gen_f.trainable_variables)
        dx_grads = tape.gradient(disc_x_loss, disc_x.trainable_variables)
        dy_grads = tape.gradient(disc_y_loss, disc_y.trainable_variables)

        g_opt.apply_gradients(zip(g_grads, gen_g.trainable_variables))
        f_opt.apply_gradients(zip(f_grads, gen_f.trainable_variables))
        dx_opt.apply_gradients(zip(dx_grads, disc_x.trainable_variables))
        dy_opt.apply_gradients(zip(dy_grads, disc_y.trainable_variables))

        return {
            "gen_g": total_gen_g_loss,
            "gen_f": total_gen_f_loss,
            "disc_x": disc_x_loss,
            "disc_y": disc_y_loss,
        }

    return train_step


def train_and_generate_for_grade(target_grade: int):
    src_grade = int(CFG.CYCLEGAN_SOURCE_GRADE)
    src_files = list_grade_images(src_grade)
    tgt_files = list_grade_images(target_grade)

    if len(src_files) < CFG.CYCLEGAN_BATCH_SIZE or len(tgt_files) < CFG.CYCLEGAN_BATCH_SIZE:
        print(f"  Skipping grade {target_grade}: not enough images for CycleGAN training.")
        return 0

    print(f"\nTraining CycleGAN for domain {src_grade} -> {target_grade}")
    print(f"  Source images: {len(src_files)} | Target images: {len(tgt_files)}")

    src_ds = make_dataset(src_files).repeat()
    tgt_ds = make_dataset(tgt_files).repeat()

    steps_per_epoch = max(1, min(len(src_files), len(tgt_files)) // CFG.CYCLEGAN_BATCH_SIZE)

    gen_g = build_generator()  # X -> Y
    gen_f = build_generator()  # Y -> X
    disc_x = build_discriminator()
    disc_y = build_discriminator()

    g_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
    f_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
    dx_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
    dy_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)

    train_step = make_train_step(gen_g, gen_f, disc_x, disc_y, g_opt, f_opt, dx_opt, dy_opt)

    src_iter = iter(src_ds)
    tgt_iter = iter(tgt_ds)

    for epoch in range(1, CFG.CYCLEGAN_EPOCHS + 1):
        losses = []
        pbar = tqdm(range(steps_per_epoch), desc=f"  Epoch {epoch}/{CFG.CYCLEGAN_EPOCHS}", leave=False)
        for _ in pbar:
            real_x = next(src_iter)
            real_y = next(tgt_iter)
            metrics = train_step(real_x, real_y)
            losses.append([float(metrics[k]) for k in ["gen_g", "gen_f", "disc_x", "disc_y"]])

        m = np.mean(np.array(losses), axis=0)
        print(
            f"  Epoch {epoch}: gen_g={m[0]:.3f} gen_f={m[1]:.3f} "
            f"disc_x={m[2]:.3f} disc_y={m[3]:.3f}"
        )

    out_dir = os.path.join(CFG.CYCLEGAN_DIR, str(target_grade))
    os.makedirs(out_dir, exist_ok=True)

    if CFG.CYCLEGAN_GEN_PER_GRADE <= 0:
        return 0

    rng = np.random.default_rng(SEED + target_grade)
    gen_count = min(CFG.CYCLEGAN_GEN_PER_GRADE, len(src_files))
    src_pick = rng.choice(src_files, size=gen_count, replace=False)

    written = 0
    for i, path in enumerate(src_pick):
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (CFG.CYCLEGAN_IMG_SIZE, CFG.CYCLEGAN_IMG_SIZE), interpolation=cv2.INTER_LANCZOS4)
        x = img.astype(np.float32) / 127.5 - 1.0
        x = np.expand_dims(x, axis=0)

        y = gen_g(x, training=False)[0].numpy()
        y = ((y + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

        out_name = f"cyclegan_g{src_grade}_to_g{target_grade}_{i:04d}.png"
        out_path = os.path.join(out_dir, out_name)
        cv2.imwrite(out_path, cv2.cvtColor(y, cv2.COLOR_RGB2BGR))
        written += 1

    print(f"  Generated synthetic images for grade {target_grade}: {written}")
    return written


def main():
    print("=" * 60)
    print("STEP 02B — CycleGAN Synthetic Data Generation")
    print("=" * 60)

    if not CFG.USE_CYCLEGAN_AUG:
        print("CycleGAN augmentation disabled in config.py (USE_CYCLEGAN_AUG=False)")
        return

    missing = []
    for g in [CFG.CYCLEGAN_SOURCE_GRADE] + list(CFG.CYCLEGAN_TARGET_GRADES):
        p = os.path.join(CFG.PROCESSED_DIR, "train", str(g))
        if not os.path.isdir(p):
            missing.append(p)

    if missing:
        print("Run preprocessing first. Missing folders:")
        for p in missing:
            print(f"  - {os.path.relpath(p, CFG.BASE_DIR)}")
        print("\nRun: python src/02_preprocess.py")
        return

    total = 0
    for tg in CFG.CYCLEGAN_TARGET_GRADES:
        total += train_and_generate_for_grade(int(tg))

    print("\n" + "=" * 60)
    print("CycleGAN generation complete.")
    print(f"Total synthetic images generated: {total}")
    print(f"Saved under: {os.path.relpath(CFG.CYCLEGAN_DIR, CFG.BASE_DIR)}")
    print("Next: python src/03_train.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
