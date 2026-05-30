# Lecture 11 — Assignment 2: Experiment — Conv2DTranspose vs UpSampling2D + Conv2D
# Task: Build two generator variants. Train both. Compare quality, params, speed, checkerboard artifacts.
# Prior: Lectures 3 (conv math), 10 (1×1 conv), 11 (learnable upsampling)
# Required metric: comparison table + visual judgment on artifacts

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers

os.makedirs("outputs", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

# ─────────────────────────────────────────────
# Setup MNIST (same as A1)
# ─────────────────────────────────────────────

(train_images, _), (_, _) = tf.keras.datasets.mnist.load_data()
train_images = train_images.reshape(60000, 28, 28, 1).astype('float32')
train_images = (train_images - 127.5) / 127.5

BATCH_SIZE = 256
NOISE_DIM = 100
EPOCHS = 15
train_dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(60000).batch(BATCH_SIZE)

# ─────────────────────────────────────────────
# GENERATOR A: Conv2DTranspose-based (the class notebook)
# ─────────────────────────────────────────────

def make_generator_A():
    m = tf.keras.Sequential(name='Gen-A-Conv2DTranspose')
    m.add(layers.Dense(7*7*256, use_bias=False, input_shape=(NOISE_DIM,)))
    m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
    m.add(layers.Reshape((7, 7, 256)))
    m.add(layers.Conv2DTranspose(128, 5, strides=1, padding='same', use_bias=False))
    m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
    m.add(layers.Conv2DTranspose(64, 5, strides=2, padding='same', use_bias=False))
    m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
    m.add(layers.Conv2DTranspose(1, 5, strides=2, padding='same', use_bias=False, activation='tanh'))
    return m

# ─────────────────────────────────────────────
# GENERATOR B: UpSampling2D + Conv2D
# Same architecture, but replace Conv2DTranspose(stride=2) with UpSampling2D(2) + Conv2D
# ─────────────────────────────────────────────

def make_generator_B():
    m = tf.keras.Sequential(name='Gen-B-UpSampling')

    # TODO: Build the same shape as Generator A but use:
    #   layers.UpSampling2D(size=2)
    #   layers.Conv2D(filters, kernel, padding='same', use_bias=False)
    # instead of layers.Conv2DTranspose(filters, kernel, strides=2, padding='same', use_bias=False)
    # The Conv2DTranspose(stride=1) layer stays as-is (no upsampling there).

    # m.add(layers.Dense(7*7*256, use_bias=False, input_shape=(NOISE_DIM,)))
    # m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
    # m.add(layers.Reshape((7, 7, 256)))
    # m.add(layers.Conv2D(128, 5, strides=1, padding='same', use_bias=False))   # no upsample yet
    # m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
    # m.add(layers.UpSampling2D(size=2))    # 7 → 14
    # m.add(layers.Conv2D(64, 5, padding='same', use_bias=False))
    # m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
    # m.add(layers.UpSampling2D(size=2))    # 14 → 28
    # m.add(layers.Conv2D(1, 5, padding='same', use_bias=False, activation='tanh'))

    # --- YOUR CODE HERE ---

    return m

# ─────────────────────────────────────────────
# Shared discriminator
# ─────────────────────────────────────────────

def make_discriminator():
    m = tf.keras.Sequential(name='Discriminator')
    m.add(layers.Conv2D(64, 5, strides=2, padding='same', input_shape=(28, 28, 1)))
    m.add(layers.LeakyReLU()); m.add(layers.Dropout(0.3))
    m.add(layers.Conv2D(128, 5, strides=2, padding='same'))
    m.add(layers.LeakyReLU()); m.add(layers.Dropout(0.3))
    m.add(layers.Flatten()); m.add(layers.Dense(1))
    return m

# ─────────────────────────────────────────────
# Loss + optimizers + train_step factory
# ─────────────────────────────────────────────

cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real_out, fake_out):
    return cross_entropy(tf.ones_like(real_out), real_out) + \
           cross_entropy(tf.zeros_like(fake_out), fake_out)

def generator_loss(fake_out):
    return cross_entropy(tf.ones_like(fake_out), fake_out)

def make_train_step(generator, discriminator, gen_opt, disc_opt):
    @tf.function
    def train_step(images):
        noise = tf.random.normal([BATCH_SIZE, NOISE_DIM])
        with tf.GradientTape() as gtape, tf.GradientTape() as dtape:
            gen_imgs = generator(noise, training=True)
            real_out = discriminator(images, training=True)
            fake_out = discriminator(gen_imgs, training=True)
            gl = generator_loss(fake_out)
            dl = discriminator_loss(real_out, fake_out)
        g_grads = gtape.gradient(gl, generator.trainable_variables)
        d_grads = dtape.gradient(dl, discriminator.trainable_variables)
        gen_opt.apply_gradients(zip(g_grads, generator.trainable_variables))
        disc_opt.apply_gradients(zip(d_grads, discriminator.trainable_variables))
        return gl, dl, tf.reduce_mean(tf.sigmoid(fake_out))
    return train_step

# ─────────────────────────────────────────────
# Train both variants
# ─────────────────────────────────────────────

results = {}
seed = tf.random.normal([16, NOISE_DIM])

for variant_name, builder in [("A: Conv2DTranspose", make_generator_A),
                               ("B: UpSampling + Conv2D", make_generator_B)]:
    print(f"\n{'='*50}\nTraining: {variant_name}\n{'='*50}")
    gen = builder()
    if gen is None or not gen.layers:
        print("NOT IMPLEMENTED — skipping")
        continue

    disc = make_discriminator()
    gen_opt = tf.keras.optimizers.Adam(1e-4)
    disc_opt = tf.keras.optimizers.Adam(1e-4)
    step = make_train_step(gen, disc, gen_opt, disc_opt)

    n_params = gen.count_params()
    last_d_g_z = 0.0
    t_total = 0.0
    for epoch in range(EPOCHS):
        t0 = time.time()
        for batch in train_dataset:
            _, _, d_g_z = step(batch)
        elapsed = time.time() - t0
        t_total += elapsed
        last_d_g_z = float(d_g_z)
        print(f"  Epoch {epoch+1}: D(G(z))_sigmoid={last_d_g_z:.4f}, time={elapsed:.1f}s")

    # Save final samples for visual judgment
    samples = (gen(seed, training=False) + 1) / 2.0
    fig, axes = plt.subplots(4, 4, figsize=(6, 6))
    for i in range(16):
        axes[i//4, i%4].imshow(samples[i, :, :, 0], cmap='gray')
        axes[i//4, i%4].axis('off')
    plt.suptitle(f'{variant_name} — Final Samples')
    plt.tight_layout()
    safe_name = variant_name.split(':')[0].strip()
    plt.savefig(f'outputs/lec11_a2_variant_{safe_name}.png')
    plt.close()

    results[variant_name] = dict(params=n_params, time_per_epoch=t_total/EPOCHS,
                                  final_dgz=last_d_g_z)

# ─────────────────────────────────────────────
# Comparison table
# ─────────────────────────────────────────────

print("\n" + "="*75)
print(f"{'Variant':<28}|{'Params':>10}|{'Time/epoch':>12}|{'Final D(G(z))':>15}")
print("-"*75)
for name, r in results.items():
    print(f"{name:<28}|{r['params']:>10,}|{r['time_per_epoch']:>11.1f}s|{r['final_dgz']:>15.4f}")
print("="*75)

# ─────────────────────────────────────────────
# Answer in comments
# ─────────────────────────────────────────────

# Q1: Which variant has fewer parameters?
# A1: TODO

# Q2: Did Variant A (Conv2DTranspose) show checkerboard artifacts?
#     (Look at outputs/lec11_a2_variant_A.png — periodic grid-like patterns?)
# A2: TODO

# Q3: For real-time inference (~5ms budget), which would you pick? Why?
# A3: TODO

# Q4: For producing synthetic dashcam patches for training augmentation,
#     which variant would you use? (Quality vs speed trade-off)
# A4: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Comparison table
# Visual judgment on checkerboard artifacts
# Final variant choice + 1 sentence justification
# ─────────────────────────────────────────────
