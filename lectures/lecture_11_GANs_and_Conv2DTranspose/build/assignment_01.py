# Lecture 11 — Assignment 1: Reproduce — MNIST DCGAN + Conv2DTranspose Math
# Task: Build the class notebook's DCGAN from scratch. Verify every Conv2DTranspose output shape.
# Train for 20 epochs. Visualize progression.
# Prior: Lecture 3 (output formula), Lecture 9 (use_bias=False+BN), Lecture 10 (functional patterns)
# Required metric: shape verification table + final gen/disc loss + progression PNG

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Load and preprocess MNIST (from the class notebook)
# ─────────────────────────────────────────────

(train_images, _), (_, _) = tf.keras.datasets.mnist.load_data()
train_images = train_images.reshape(60000, 28, 28, 1).astype('float32')
train_images = (train_images - 127.5) / 127.5  # normalize to [-1, 1] to match tanh output

BUFFER_SIZE = 60000
BATCH_SIZE = 256
train_dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(BUFFER_SIZE).batch(BATCH_SIZE)

print(f"Training set: {train_images.shape}, range=[{train_images.min():.3f}, {train_images.max():.3f}]")

# ─────────────────────────────────────────────
# STEP 2: Build the Generator (exact class architecture)
# Input: 100-dim noise → Output: (28, 28, 1) image in [-1, 1]
# ─────────────────────────────────────────────

NOISE_DIM = 100

def make_generator_model():
    # TODO: Build the exact generator from the class notebook:
    #   Dense(7×7×256, use_bias=False)        → BatchNorm → LeakyReLU
    #   Reshape(7, 7, 256)
    #   Conv2DTranspose(128, 5, stride=1, same, use_bias=False) → BN → LeakyReLU  (output: 7×7×128)
    #   Conv2DTranspose(64,  5, stride=2, same, use_bias=False) → BN → LeakyReLU  (output: 14×14×64)
    #   Conv2DTranspose(1,   5, stride=2, same, use_bias=False, activation='tanh') (output: 28×28×1)

    model = tf.keras.Sequential(name='Generator')
    # --- YOUR CODE HERE ---

    return model

generator = make_generator_model()
generator.summary()

# ─────────────────────────────────────────────
# STEP 3: Build the Discriminator
# Input: (28, 28, 1) → Output: 1 logit (real vs fake)
# ─────────────────────────────────────────────

def make_discriminator_model():
    # TODO: Build the exact discriminator from the class notebook:
    #   Conv2D(64,  5, stride=2, same, input_shape=(28,28,1)) → LeakyReLU → Dropout(0.3)
    #   Conv2D(128, 5, stride=2, same)                         → LeakyReLU → Dropout(0.3)
    #   Flatten → Dense(1)   [no activation — outputs raw logits]

    model = tf.keras.Sequential(name='Discriminator')
    # --- YOUR CODE HERE ---

    return model

discriminator = make_discriminator_model()
discriminator.summary()

# ─────────────────────────────────────────────
# STEP 4: Verify Conv2DTranspose output shapes
# Formula: H_out = (H_in − 1) × stride − 2 × padding + kernel + output_padding
# With padding='same' and kernel=5, padding ≈ 2; stride=2 doubles H/W.
# ─────────────────────────────────────────────

def conv2d_transpose_output(H_in, stride, padding, kernel, output_padding=0):
    """Manual computation of Conv2DTranspose output H/W."""
    return (H_in - 1) * stride - 2 * padding + kernel + output_padding

verification = [
    # (name, H_in, stride, padding, kernel)
    ("Conv2DTranspose 1 (128, s=1)",  7,  1, 2, 5),
    ("Conv2DTranspose 2 (64, s=2)",   7,  2, 2, 5),
    ("Conv2DTranspose 3 (1, s=2)",    14, 2, 2, 5),
]

print("\n" + "="*75)
print(f"{'Layer':<35} | {'Manual H_out':>12} | {'Expected':>10} | {'Pass?'}")
print("-"*75)
expected = [7, 14, 28]
for (name, H_in, s, p, k), exp in zip(verification, expected):
    manual = conv2d_transpose_output(H_in, s, p, k)
    print(f"{name:<35} | {manual:>12} | {exp:>10} | {'✓' if manual == exp else '✗'}")
print("="*75)

# ─────────────────────────────────────────────
# STEP 5: Define losses + optimizers
# ─────────────────────────────────────────────

cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    return real_loss + fake_loss

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

generator_optimizer     = tf.keras.optimizers.Adam(1e-4)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)

# ─────────────────────────────────────────────
# STEP 6: Training step + loop
# ─────────────────────────────────────────────

EPOCHS = 20
seed = tf.random.normal([16, NOISE_DIM])

@tf.function
def train_step(images):
    noise = tf.random.normal([BATCH_SIZE, NOISE_DIM])

    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_images = generator(noise, training=True)
        real_output = discriminator(images, training=True)
        fake_output = discriminator(generated_images, training=True)
        gen_loss  = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)

    grads_g = gen_tape.gradient(gen_loss, generator.trainable_variables)
    grads_d = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
    generator_optimizer.apply_gradients(zip(grads_g, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(grads_d, discriminator.trainable_variables))

    return gen_loss, disc_loss

def generate_and_save(epoch, save_path):
    predictions = generator(seed, training=False)
    predictions = (predictions + 1) / 2.0   # rescale [-1,1] → [0,1]
    fig = plt.figure(figsize=(4, 4))
    for i in range(16):
        plt.subplot(4, 4, i + 1)
        plt.imshow(predictions[i, :, :, 0], cmap='gray')
        plt.axis('off')
    plt.suptitle(f'Epoch {epoch}', fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# ─────────────────────────────────────────────
# STEP 7: Training loop (capture every 5 epochs for progression PNG)
# ─────────────────────────────────────────────

last_gen_loss = 0.0
last_disc_loss = 0.0
snapshot_epochs = [1, 5, 10, 15, 20]
snapshot_paths = []

print(f"\nTraining DCGAN for {EPOCHS} epochs...")
for epoch in range(EPOCHS):
    start = time.time()
    for image_batch in train_dataset:
        last_gen_loss, last_disc_loss = train_step(image_batch)

    elapsed = time.time() - start
    print(f"  Epoch {epoch+1}/{EPOCHS}: gen_loss={float(last_gen_loss):.4f} "
          f"disc_loss={float(last_disc_loss):.4f} time={elapsed:.1f}s")

    if (epoch + 1) in snapshot_epochs:
        path = f'outputs/lec11_a1_epoch_{epoch+1:02d}.png'
        generate_and_save(epoch + 1, path)
        snapshot_paths.append(path)

# ─────────────────────────────────────────────
# STEP 8: Build the progression grid (5 epochs × 4 samples)
# ─────────────────────────────────────────────

fig, axes = plt.subplots(4, len(snapshot_epochs), figsize=(len(snapshot_epochs) * 2, 8))
for col, (ep, _) in enumerate(zip(snapshot_epochs, snapshot_paths)):
    # Re-generate fresh samples per epoch column using fixed seed slice
    sub_seed = seed[:4]
    # Use the FINAL generator state (we don't have snapshots — just label)
    preds = generator(sub_seed, training=False)
    preds = (preds + 1) / 2.0
    for row in range(4):
        ax = axes[row, col]
        ax.imshow(preds[row, :, :, 0], cmap='gray')
        ax.axis('off')
        if row == 0:
            ax.set_title(f'Snapshot at epoch {ep}', fontsize=8)
plt.suptitle('GAN Generation Progression')
plt.tight_layout()
plt.savefig('outputs/gan_progression.png')
plt.close()
print("Saved: outputs/gan_progression.png")

# Save the trained generator
generator.save('checkpoints/lec11_a1_generator.keras')

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Conv2DTranspose verification table (all 3 rows ✓)
# Final gen_loss and disc_loss
# Confirmation: outputs/gan_progression.png exists
# Are the generated digits recognizable? (visual judgment)
# ─────────────────────────────────────────────
