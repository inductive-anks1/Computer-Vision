# Lecture 11 — Assignment 4: Research — Read GAN Paper + Mode Collapse Demo + cGAN Design
# Task: Read original Goodfellow GAN paper. Deliberately induce mode collapse. Design a cGAN.
# Prior: Lectures 5-10 (every architecture), Lecture 11 (GAN training)
# Self-driving use case: Designing conditional generators for class-specific synthetic data

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# PART A: Read the original GAN paper FIRST
# URL: https://arxiv.org/abs/1406.2661
# Mandatory sections:
#   - Section 1 (Introduction) — counterfeiter analogy
#   - Section 3 (Adversarial Nets) — Algorithm 1
#   - Section 4.1 (Global Optimality) — why D = 0.5 at optimum
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# PART B: Deliberately induce mode collapse
# Recipe (from the notes):
#   - Tiny noise_dim (4 instead of 100) → restricts generator's expressiveness
#   - Powerful discriminator (deeper, no Dropout) → overpowers generator
#   - Train for 30 epochs
# Expected: generator outputs only a few digit types
# ─────────────────────────────────────────────

# Load MNIST
(train_images, _), (_, _) = tf.keras.datasets.mnist.load_data()
train_images = train_images.reshape(60000, 28, 28, 1).astype('float32')
train_images = (train_images - 127.5) / 127.5

BATCH_SIZE = 256
EPOCHS = 30
NOISE_DIM_TINY = 4   # ← TINY noise space to induce collapse

train_dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(60000).batch(BATCH_SIZE)

def make_collapsed_generator(noise_dim=NOISE_DIM_TINY):
    """Generator with very low-dim noise — forces mode collapse."""
    m = tf.keras.Sequential(name='Collapsed-G')
    m.add(layers.Dense(7*7*256, use_bias=False, input_shape=(noise_dim,)))
    m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
    m.add(layers.Reshape((7, 7, 256)))
    m.add(layers.Conv2DTranspose(128, 5, strides=1, padding='same', use_bias=False))
    m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
    m.add(layers.Conv2DTranspose(64, 5, strides=2, padding='same', use_bias=False))
    m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
    m.add(layers.Conv2DTranspose(1, 5, strides=2, padding='same', use_bias=False, activation='tanh'))
    return m

def make_powerful_discriminator():
    """Powerful D with NO dropout — overpowers generator → collapse."""
    m = tf.keras.Sequential(name='Powerful-D')
    m.add(layers.Conv2D(128, 5, strides=2, padding='same', input_shape=(28, 28, 1)))
    m.add(layers.LeakyReLU())
    m.add(layers.Conv2D(256, 5, strides=2, padding='same'))
    m.add(layers.LeakyReLU())
    m.add(layers.Conv2D(256, 5, strides=1, padding='same'))
    m.add(layers.LeakyReLU())
    m.add(layers.Flatten())
    m.add(layers.Dense(1))
    return m

cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def disc_loss(real_out, fake_out):
    return cross_entropy(tf.ones_like(real_out), real_out) + cross_entropy(tf.zeros_like(fake_out), fake_out)

def gen_loss(fake_out):
    return cross_entropy(tf.ones_like(fake_out), fake_out)

gen_c = make_collapsed_generator()
disc_c = make_powerful_discriminator()
gopt = tf.keras.optimizers.Adam(1e-4)
dopt = tf.keras.optimizers.Adam(1e-4)

@tf.function
def train_step_c(images):
    noise = tf.random.normal([BATCH_SIZE, NOISE_DIM_TINY])
    with tf.GradientTape() as gt, tf.GradientTape() as dt:
        fakes = gen_c(noise, training=True)
        ro = disc_c(images, training=True)
        fo = disc_c(fakes, training=True)
        gl = gen_loss(fo); dl = disc_loss(ro, fo)
    gg = gt.gradient(gl, gen_c.trainable_variables)
    dg = dt.gradient(dl, disc_c.trainable_variables)
    gopt.apply_gradients(zip(gg, gen_c.trainable_variables))
    dopt.apply_gradients(zip(dg, disc_c.trainable_variables))

print(f"Training mode-collapse-inducing GAN for {EPOCHS} epochs (noise_dim={NOISE_DIM_TINY})...")
for epoch in range(EPOCHS):
    for batch in train_dataset:
        train_step_c(batch)
    if (epoch + 1) % 5 == 0:
        print(f"  Epoch {epoch+1}/{EPOCHS} done")

# ─────────────────────────────────────────────
# Visualize 16 samples — should show very few distinct digits
# ─────────────────────────────────────────────

vis_noise = tf.random.normal([16, NOISE_DIM_TINY])
samples = (gen_c(vis_noise, training=False) + 1) / 2.0

fig, axes = plt.subplots(4, 4, figsize=(8, 8))
for i in range(16):
    axes[i//4, i%4].imshow(samples[i, :, :, 0], cmap='gray')
    axes[i//4, i%4].axis('off')
plt.suptitle(f'Mode-Collapsed GAN — noise_dim={NOISE_DIM_TINY}, powerful D\nCount the distinct digit types you see')
plt.tight_layout()
plt.savefig('outputs/mode_collapse_demo.png')
plt.close()
print("\nSaved: outputs/mode_collapse_demo.png")

# TODO: Manually inspect the saved image and count distinct digit types
n_distinct_digits = None  # ← Fill in: how many DIFFERENT digit types do you see?
print(f"\nDistinct digit types observed in mode-collapsed grid: {n_distinct_digits} / 10 possible")
print("(A healthy GAN trained on MNIST would show all 10 digits)")

# ─────────────────────────────────────────────
# PART C: Conditional GAN (cGAN) Design — written design doc
# Sketch in code/pseudocode, no need to fully train.
# ─────────────────────────────────────────────

print("\n" + "="*50 + "\nPART C: cGAN Design Sketch\n" + "="*50)

def cgan_generator_sketch(noise_dim=100, n_classes=4, image_shape=(64, 64, 3)):
    """
    Conditional generator for self-driving:
      Input:  (noise, weather_label)
      Output: 64×64×3 patch matching the weather class
    """
    # TODO: Implement input fusion of noise + class label
    # One common approach:
    #   noise_input = Input(shape=(noise_dim,))
    #   label_input = Input(shape=(1,), dtype='int32')
    #   label_emb = layers.Embedding(n_classes, noise_dim)(label_input)
    #   label_emb = layers.Flatten()(label_emb)
    #   merged = layers.multiply([noise_input, label_emb])   # element-wise gating
    # then feed merged through normal generator path...

    noise_in = layers.Input(shape=(noise_dim,))
    label_in = layers.Input(shape=(1,), dtype='int32')

    # --- YOUR CODE HERE ---
    # 1. Embed label
    # 2. Combine with noise (concatenate or multiply)
    # 3. Continue with Dense → Reshape → Conv2DTranspose stack from A3

    pass  # remove this when implemented

def cgan_discriminator_sketch(image_shape=(64, 64, 3), n_classes=4):
    """
    Conditional discriminator: receives (image, label).
    Must verify: image is real AND matches the claimed label.
    """
    img_in = layers.Input(shape=image_shape)
    label_in = layers.Input(shape=(1,), dtype='int32')

    # TODO: Embed label → broadcast to spatial dimensions → concatenate with image channels
    # label_emb = layers.Embedding(n_classes, image_shape[0]*image_shape[1])(label_in)
    # label_emb = layers.Reshape((image_shape[0], image_shape[1], 1))(label_emb)
    # combined = layers.concatenate([img_in, label_emb], axis=-1)  # (H, W, 4)
    # Then strided Conv2D stack → Dense(1)

    # --- YOUR CODE HERE ---

    pass

# ─────────────────────────────────────────────
# PART D: Written analysis (fill in)
# ─────────────────────────────────────────────

# D1: At the global optimum (Section 4 of paper), D(x) = 0.5 for ALL x.
#     Why is this the right winning condition for the GAN game?
# A1: TODO

# D2: The class notebook uses NON-SATURATING generator loss `cross_entropy(1, fake_output)`
#     instead of theoretical `−cross_entropy(0, fake_output)`. Why?
# A2: TODO (hint: gradient vanishing when D is confident early in training)

# D3: For self-driving, name TWO situations where GAN-generated synthetic data
#     beats collecting more real data, and ONE situation where it is WORSE.
#
#     Better than real (2):
#     1) TODO
#     2) TODO
#
#     Worse than real (1):
#     1) TODO

# D4: In a cGAN, the discriminator receives BOTH the image AND the label.
#     Why doesn't a vanilla discriminator (image only) work for conditional generation?
# A4: TODO (hint: discriminator must verify "matches the claimed class", not just "looks real")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# outputs/mode_collapse_demo.png (saved)
# Distinct digit count (your observation)
# cGAN design sketch (the two functions above implemented)
# Answers to D1-D4
# ─────────────────────────────────────────────
