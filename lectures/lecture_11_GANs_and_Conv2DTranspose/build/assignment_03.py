# Lecture 11 — Assignment 3: Pipeline — modules/synthetic_data_gen.py
# Task: GAN-based synthetic dashcam patch generator. Use synthetic patches to augment training set.
# Show backbone_v1 val_accuracy improvement when trained on real + synthetic vs real alone.
# Prior: Lectures 5+8+9 (backbone interfaces), Lecture 6 (augmentation), Lecture 11 (GAN training)
# Self-driving use case: Rare-event augmentation via generative synthesis

# ─────────────────────────────────────────────────────────────────────────────
# First: create modules/synthetic_data_gen.py following the interface below.
# Then run this script to verify end-to-end.
# ─────────────────────────────────────────────────────────────────────────────

# modules/synthetic_data_gen.py interface:
#
# import os
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras import layers
#
# class SyntheticDashcamGenerator:
#     NOISE_DIM = 100
#     OUTPUT_SHAPE = (64, 64, 3)
#
#     def __init__(self):
#         self.generator = None
#         self.discriminator = None
#         self.gen_optimizer = None
#         self.disc_optimizer = None
#         self.cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)
#
#     def build_generator(self):
#         m = tf.keras.Sequential(name='Generator-64')
#         m.add(layers.Dense(8*8*256, use_bias=False, input_shape=(self.NOISE_DIM,)))
#         m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
#         m.add(layers.Reshape((8, 8, 256)))
#         m.add(layers.Conv2DTranspose(128, 5, strides=2, padding='same', use_bias=False))   # 8→16
#         m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
#         m.add(layers.Conv2DTranspose(64, 5, strides=2, padding='same', use_bias=False))    # 16→32
#         m.add(layers.BatchNormalization()); m.add(layers.LeakyReLU())
#         m.add(layers.Conv2DTranspose(3, 5, strides=2, padding='same', use_bias=False, activation='tanh'))  # 32→64
#         self.generator = m
#         return m
#
#     def build_discriminator(self):
#         m = tf.keras.Sequential(name='Discriminator-64')
#         m.add(layers.Conv2D(64, 5, strides=2, padding='same', input_shape=self.OUTPUT_SHAPE))   # 64→32
#         m.add(layers.LeakyReLU()); m.add(layers.Dropout(0.3))
#         m.add(layers.Conv2D(128, 5, strides=2, padding='same'))   # 32→16
#         m.add(layers.LeakyReLU()); m.add(layers.Dropout(0.3))
#         m.add(layers.Conv2D(128, 5, strides=2, padding='same'))   # 16→8
#         m.add(layers.LeakyReLU()); m.add(layers.Dropout(0.3))
#         m.add(layers.Flatten()); m.add(layers.Dense(1))
#         self.discriminator = m
#         return m
#
#     def compile(self, lr=1e-4):
#         self.gen_optimizer = tf.keras.optimizers.Adam(lr)
#         self.disc_optimizer = tf.keras.optimizers.Adam(lr)
#
#     def _disc_loss(self, real_out, fake_out):
#         return self.cross_entropy(tf.ones_like(real_out), real_out) + \
#                self.cross_entropy(tf.zeros_like(fake_out), fake_out)
#
#     def _gen_loss(self, fake_out):
#         return self.cross_entropy(tf.ones_like(fake_out), fake_out)
#
#     @tf.function
#     def _train_step(self, images, batch_size):
#         noise = tf.random.normal([batch_size, self.NOISE_DIM])
#         with tf.GradientTape() as gt, tf.GradientTape() as dt:
#             gen_imgs = self.generator(noise, training=True)
#             real_out = self.discriminator(images, training=True)
#             fake_out = self.discriminator(gen_imgs, training=True)
#             gl = self._gen_loss(fake_out)
#             dl = self._disc_loss(real_out, fake_out)
#         g_grad = gt.gradient(gl, self.generator.trainable_variables)
#         d_grad = dt.gradient(dl, self.discriminator.trainable_variables)
#         self.gen_optimizer.apply_gradients(zip(g_grad, self.generator.trainable_variables))
#         self.disc_optimizer.apply_gradients(zip(d_grad, self.discriminator.trainable_variables))
#         return gl, dl
#
#     def train(self, dataset, epochs=20, batch_size=32):
#         history = {'gen_loss': [], 'disc_loss': []}
#         for epoch in range(epochs):
#             gl_avg, dl_avg, n = 0.0, 0.0, 0
#             for batch in dataset:
#                 gl, dl = self._train_step(batch, batch_size)
#                 gl_avg += float(gl); dl_avg += float(dl); n += 1
#             history['gen_loss'].append(gl_avg / n)
#             history['disc_loss'].append(dl_avg / n)
#             print(f"  Epoch {epoch+1}/{epochs}: gen_loss={gl_avg/n:.4f} disc_loss={dl_avg/n:.4f}")
#         return history
#
#     def generate(self, n_samples=16, seed=None):
#         noise = tf.random.normal([n_samples, self.NOISE_DIM]) if seed is None else seed
#         imgs = self.generator(noise, training=False)
#         imgs = (imgs.numpy() + 1) / 2.0  # rescale to [0, 1]
#         return imgs
#
#     def augment_dataset(self, real_X, real_y, n_synthetic):
#         """
#         Generate n_synthetic synthetic patches. Append to real dataset.
#         Synthetic samples get label = max(real_y) + 1 (a "synthetic" placeholder)
#         OR shuffled across existing classes — see assignment for choice.
#         """
#         synth = self.generate(n_samples=n_synthetic) * 255
#         synth = synth.astype(np.uint8)
#         # Cast back to same dtype as real_X for compatibility
#         synth_float = synth.astype(real_X.dtype)
#         if real_X.max() <= 1.001:
#             synth_float = synth_float / 255.0
#         # Random class labels (or single 'synthetic' class — your choice)
#         synth_y = np.random.randint(0, real_y.max() + 1, n_synthetic, dtype=real_y.dtype)
#         X_combined = np.concatenate([real_X, synth_float])
#         y_combined = np.concatenate([real_y, synth_y])
#         idx = np.random.permutation(len(X_combined))
#         return X_combined[idx], y_combined[idx]
#
#     def save(self, path):
#         self.generator.save(path)
#
#     def load(self, path):
#         self.generator = tf.keras.models.load_model(path)

# ─────────────────────────────────────────────
# Test runner
# ─────────────────────────────────────────────

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

from modules.synthetic_data_gen import SyntheticDashcamGenerator

# ─────────────────────────────────────────────
# Build synthetic 4-class dashcam dataset (small)
# ─────────────────────────────────────────────

def make_dashcam(class_idx, n=100, size=64):
    imgs = []
    for _ in range(n):
        base = np.random.randint(50+class_idx*30, 100+class_idx*30, (size, size, 3), dtype=np.uint8)
        if class_idx == 0:  # bright + lane
            base[size//2-3:size//2+3, :, :] = 220
        elif class_idx == 1:  # bright + blobs
            for _ in range(5):
                r, c = np.random.randint(0, size-10, 2)
                base[r:r+10, c:c+10, :] = np.random.randint(50, 255, 3, dtype=np.uint8)
        elif class_idx == 2:  # dark
            base = np.random.randint(5, 50, (size, size, 3), dtype=np.uint8)
            for _ in range(4):
                r, c = np.random.randint(10, size-10, 2)
                base[r:r+3, c:c+3, :] = np.random.randint(180, 255, (3, 3, 3), dtype=np.uint8)
        else:  # grid
            for row in range(0, size, 16): base[row:row+2, :, :] = 200
            for col in range(0, size, 16): base[:, col:col+2, :] = 200
        imgs.append(base.astype(np.float32) / 255.0)
    return np.stack(imgs)

N = 80
X_real = np.concatenate([make_dashcam(i, N) for i in range(4)])
y_real = np.concatenate([np.full(N, i, dtype=np.int32) for i in range(4)])
idx = np.random.permutation(len(X_real)); X_real, y_real = X_real[idx], y_real[idx]

# ─────────────────────────────────────────────
# Train the GAN on the full real dataset (unconditional)
# ─────────────────────────────────────────────

print("="*50 + "\nTraining SyntheticDashcamGenerator\n" + "="*50)

# Normalize to [-1, 1] for the GAN
X_real_norm = X_real * 2.0 - 1.0  # [0,1] → [-1, 1]
gan_dataset = tf.data.Dataset.from_tensor_slices(X_real_norm.astype(np.float32)).shuffle(len(X_real_norm)).batch(32)

gen = SyntheticDashcamGenerator()
gen.build_generator()
gen.build_discriminator()
gen.compile(lr=1e-4)

history = gen.train(gan_dataset, epochs=20, batch_size=32)

# Save the generator
gen.save('checkpoints/synthetic_dashcam_gen.h5')
print("\nSaved: checkpoints/synthetic_dashcam_gen.h5")

# ─────────────────────────────────────────────
# Generate 16 synthetic patches and visualize
# ─────────────────────────────────────────────

print("\nGenerating 16 synthetic patches...")
synth_batch = gen.generate(n_samples=16)
print(f"  Shape: {synth_batch.shape}, range: [{synth_batch.min():.3f}, {synth_batch.max():.3f}]")

fig, axes = plt.subplots(4, 4, figsize=(8, 8))
for i in range(16):
    axes[i//4, i%4].imshow(np.clip(synth_batch[i], 0, 1))
    axes[i//4, i%4].axis('off')
plt.suptitle('GAN-Generated Synthetic Dashcam Patches')
plt.tight_layout()
plt.savefig('outputs/v11_synthetic_patches.png')
plt.close()
print("Saved: outputs/v11_synthetic_patches.png")

# ─────────────────────────────────────────────
# Augment the dataset and retrain backbone_v1
# ─────────────────────────────────────────────

try:
    from modules.backbone_v1 import DrivingSceneClassifier

    # Baseline: real-only training
    print("\n--- Baseline: backbone_v1 on REAL only ---")
    sp = int(0.8 * len(X_real))
    X_tr, X_val = X_real[:sp], X_real[sp:]
    y_tr, y_val = y_real[:sp], y_real[sp:]

    v1_real = DrivingSceneClassifier()
    v1_real.build_model()
    h_real = v1_real.train(X_tr, y_tr, epochs=10, validation_split=0.2)
    real_val_acc = max(h_real.history['val_accuracy'])
    print(f"Real-only val_accuracy: {real_val_acc:.4f}")

    # Augmented: real + synthetic
    print("\n--- Augmented: backbone_v1 on REAL + SYNTHETIC ---")
    X_aug, y_aug = gen.augment_dataset(X_tr, y_tr, n_synthetic=len(X_tr))
    print(f"Augmented dataset size: {X_aug.shape}")

    v1_aug = DrivingSceneClassifier()
    v1_aug.build_model()
    h_aug = v1_aug.train(X_aug, y_aug, epochs=10, validation_split=0.2)
    aug_val_acc = max(h_aug.history['val_accuracy'])
    print(f"Augmented val_accuracy: {aug_val_acc:.4f}")

    print("\n" + "="*55)
    print(f"{'Training Data':<25}|{'Size':>8}|{'Val Accuracy':>14}")
    print("-"*55)
    print(f"{'Real only':<25}|{len(X_tr):>8}|{real_val_acc:>14.4f}")
    print(f"{'Real + synthetic':<25}|{len(X_aug):>8}|{aug_val_acc:>14.4f}")
    print(f"{'Δ improvement':<25}|{'-':>8}|{aug_val_acc-real_val_acc:>+14.4f}")
    print("="*55)
except Exception as e:
    print(f"\nbackbone_v1 comparison skipped: {e}")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Synthetic patch visualization saved
# Final GAN gen_loss + disc_loss
# backbone_v1 val_acc: real-only vs real+synthetic
# Did synthetic data help, hurt, or no effect? (1 sentence)
# ─────────────────────────────────────────────
