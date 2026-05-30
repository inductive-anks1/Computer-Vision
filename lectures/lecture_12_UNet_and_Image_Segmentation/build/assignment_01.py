# Lecture 12 — Assignment 1: Reproduce — U-Net from Scratch + Skip Connection Math
# Task: Build U-Net for 128×128×3 input. Verify skip connection shapes. Train on synthetic drivable-road.
# Prior: Lecture 3 (output formula), Lecture 9 (skip connections — but CONCAT here), Lecture 11 (Conv2DTranspose)
# Self-driving use case: Binary drivable-road segmentation
# Required metric: ~31M params + shape verification + per-class IoU + side-by-side visualization

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# PART A: Implement conv_block helper (from the slides)
# ─────────────────────────────────────────────

def conv_block(x, filters):
    """
    From the slides: two stacked 3×3 conv layers with same padding + ReLU.
    The basic encoder/decoder building block of U-Net.
    """
    # TODO: Implement the two-conv block
    # x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    # x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    # return x

    # --- YOUR CODE HERE ---
    pass

# ─────────────────────────────────────────────
# PART B: Build the full U-Net (128×128×3 input)
# ─────────────────────────────────────────────

def build_unet(input_shape=(128, 128, 3), n_classes=2):
    """
    Full U-Net architecture:
      Encoder: 4 levels [conv_block + maxpool]
      Bottleneck: 1 conv_block
      Decoder: 4 levels [Conv2DTranspose + concat skip + conv_block]
      Final: Conv 1×1 → softmax over n_classes
    """
    inputs = tf.keras.Input(shape=input_shape)

    # TODO: Encoder
    # c1 = conv_block(inputs, 64)         # save for skip
    # p1 = layers.MaxPooling2D(2)(c1)
    # c2 = conv_block(p1, 128)
    # p2 = layers.MaxPooling2D(2)(c2)
    # c3 = conv_block(p2, 256)
    # p3 = layers.MaxPooling2D(2)(c3)
    # c4 = conv_block(p3, 512)
    # p4 = layers.MaxPooling2D(2)(c4)

    # TODO: Bottleneck
    # bn = conv_block(p4, 1024)

    # TODO: Decoder — at each level: Conv2DTranspose(filters, 2, stride=2) → concat → conv_block
    # u4 = layers.Conv2DTranspose(512, 2, strides=2, padding='same')(bn)
    # u4 = layers.concatenate([u4, c4])
    # d4 = conv_block(u4, 512)
    # ... continue for levels 3, 2, 1

    # TODO: Final 1×1 conv to n_classes with softmax
    # outputs = layers.Conv2D(n_classes, 1, activation='softmax')(d1)

    # --- YOUR CODE HERE ---
    outputs = inputs  # replace this with your real output

    return Model(inputs, outputs, name='U-Net')

# ─────────────────────────────────────────────
# PART C: Skip connection shape verification
# ─────────────────────────────────────────────

def verify_skip_shapes():
    """
    For each decoder level, manually compute:
      - Conv2DTranspose output shape
      - Encoder skip output shape
      - Concatenated shape
    All H/W must match between up-conv and skip; channels differ.
    """
    print("=" * 70)
    print("SKIP CONNECTION SHAPE VERIFICATION (128×128×3 input)")
    print("=" * 70)
    print(f"{'Decoder Level':<22}|{'Up-conv':>18}|{'Encoder skip':>18}|{'Concat':>15}")
    print("-" * 70)

    # Expected shapes for 128×128 input
    expected = [
        ("4 (bottleneck → L4)", (16, 16, 512),  (16, 16, 512),  (16, 16, 1024)),
        ("3 (L4 → L3)",         (32, 32, 256),  (32, 32, 256),  (32, 32, 512)),
        ("2 (L3 → L2)",         (64, 64, 128),  (64, 64, 128),  (64, 64, 256)),
        ("1 (L2 → L1)",         (128, 128, 64), (128, 128, 64), (128, 128, 128)),
    ]

    for level, up, skip, concat in expected:
        match = "✓" if up[:2] == skip[:2] else "✗"
        print(f"{level:<22}|{str(up):>18}|{str(skip):>18}|{str(concat):>15} {match}")
    print("=" * 70)

verify_skip_shapes()

# ─────────────────────────────────────────────
# PART D: Synthetic drivable-road dataset
# ─────────────────────────────────────────────

def make_road_image_and_mask(size=128):
    """Generate one (image, mask) pair."""
    # Background: grass / sky / buildings
    img = np.random.randint(60, 180, (size, size, 3), dtype=np.uint8)
    img[:size//2, :, :] = np.random.randint(140, 200, (size//2, size, 3), dtype=np.uint8)  # sky

    # Mask: 0 = background, 1 = road
    mask = np.zeros((size, size), dtype=np.int32)

    # Road: grey horizontal stripe in the lower half
    road_top = size // 2 + np.random.randint(-5, 5)
    road_bot = size + np.random.randint(-3, 0)
    img[road_top:road_bot, :, :] = np.random.randint(80, 110, (road_bot-road_top, size, 3), dtype=np.uint8)
    mask[road_top:road_bot, :] = 1

    return img.astype(np.float32) / 255.0, mask

N = 200
X = np.stack([make_road_image_and_mask()[0] for _ in range(N)])
y = np.stack([make_road_image_and_mask()[1] for _ in range(N)])
# Re-pair (since make_* was called twice above)
pairs = [make_road_image_and_mask() for _ in range(N)]
X = np.stack([p[0] for p in pairs])
y = np.stack([p[1] for p in pairs])
print(f"\nDataset: X={X.shape}, y={y.shape}, classes in y: {np.unique(y)}")

sp = int(0.8 * len(X))
X_tr, X_val = X[:sp], X[sp:]
y_tr, y_val = y[:sp], y[sp:]

# ─────────────────────────────────────────────
# Build model and verify ~31M parameters
# ─────────────────────────────────────────────

model = build_unet(input_shape=(128, 128, 3), n_classes=2)
model.summary()
print(f"\nTotal parameters: {model.count_params():,}")
print("Expected: ~31M (might be less if you use 'same' padding throughout)")

# ─────────────────────────────────────────────
# Compile and train
# ─────────────────────────────────────────────

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy', tf.keras.metrics.MeanIoU(num_classes=2)]
)

print("\nTraining U-Net for 20 epochs...")
history = model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=16,
    verbose=1
)

final_val_iou = history.history.get('val_mean_io_u') or history.history.get('val_mean_io_u_1') or [0.0]
print(f"\nFinal val MeanIoU: {final_val_iou[-1]:.4f}")

# ─────────────────────────────────────────────
# Visualize predictions: input + ground truth + prediction
# ─────────────────────────────────────────────

# Predict on first 3 validation samples
preds = model.predict(X_val[:3], verbose=0)
pred_masks = np.argmax(preds, axis=-1)

fig, axes = plt.subplots(3, 3, figsize=(10, 10))
for i in range(3):
    axes[i, 0].imshow(X_val[i]); axes[i, 0].set_title('Input'); axes[i, 0].axis('off')
    axes[i, 1].imshow(y_val[i], cmap='gray', vmin=0, vmax=1); axes[i, 1].set_title('Ground Truth'); axes[i, 1].axis('off')
    axes[i, 2].imshow(pred_masks[i], cmap='gray', vmin=0, vmax=1); axes[i, 2].set_title('Prediction'); axes[i, 2].axis('off')
plt.suptitle('U-Net Drivable Road Segmentation', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/lec12_a1_segmentation.png')
plt.close()
print("Saved: outputs/lec12_a1_segmentation.png")

model.save('checkpoints/lec12_a1_unet.h5')

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Total parameters (~31M target)
# Skip connection shape table (all 4 ✓)
# Final val_mean_iou
# Visualization PNG saved
# ─────────────────────────────────────────────
