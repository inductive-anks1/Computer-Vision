# Lecture 12 — Assignment 2: Experiment — Skip Connections vs No Skip Connections
# Task: Build plain encoder-decoder (NO skip) vs U-Net (with skip). Train both on lane lines.
# Show how much skip connections improve fine spatial detail.
# Prior: Lecture 9 (skip connections), Lecture 11 (encoder-decoder), Lecture 12 (concat skip)
# Self-driving use case: Lane line segmentation (THIN lines — fine detail required)

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model
import time

os.makedirs("outputs", exist_ok=True)

def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    return x

# ─────────────────────────────────────────────
# ARCHITECTURE A: Plain encoder-decoder (NO skip)
# ─────────────────────────────────────────────

def build_plain_ed(input_shape=(128, 128, 3), n_classes=2):
    """
    Plain encoder → bottleneck → decoder, NO skip connections.
    Decoder must reconstruct spatial detail purely from the bottleneck.
    """
    inputs = tf.keras.Input(shape=input_shape)

    # Encoder
    x = conv_block(inputs, 64)
    x = layers.MaxPooling2D(2)(x)
    x = conv_block(x, 128)
    x = layers.MaxPooling2D(2)(x)
    x = conv_block(x, 256)
    x = layers.MaxPooling2D(2)(x)
    x = conv_block(x, 512)
    x = layers.MaxPooling2D(2)(x)

    # Bottleneck
    x = conv_block(x, 1024)

    # TODO: Decoder — Conv2DTranspose + conv_block, but NO concat with encoder
    # x = layers.Conv2DTranspose(512, 2, strides=2, padding='same')(x)
    # x = conv_block(x, 512)
    # x = layers.Conv2DTranspose(256, 2, strides=2, padding='same')(x)
    # x = conv_block(x, 256)
    # x = layers.Conv2DTranspose(128, 2, strides=2, padding='same')(x)
    # x = conv_block(x, 128)
    # x = layers.Conv2DTranspose(64, 2, strides=2, padding='same')(x)
    # x = conv_block(x, 64)

    # --- YOUR CODE HERE ---

    outputs = layers.Conv2D(n_classes, 1, activation='softmax')(x)
    return Model(inputs, outputs, name='Plain-ED')

# ─────────────────────────────────────────────
# ARCHITECTURE B: U-Net (with skip)
# ─────────────────────────────────────────────

def build_unet(input_shape=(128, 128, 3), n_classes=2):
    """Full U-Net with concat skip connections at every decoder level."""
    inputs = tf.keras.Input(shape=input_shape)

    # Encoder (save outputs for skip connections)
    c1 = conv_block(inputs, 64);  p1 = layers.MaxPooling2D(2)(c1)
    c2 = conv_block(p1, 128);     p2 = layers.MaxPooling2D(2)(c2)
    c3 = conv_block(p2, 256);     p3 = layers.MaxPooling2D(2)(c3)
    c4 = conv_block(p3, 512);     p4 = layers.MaxPooling2D(2)(c4)

    # Bottleneck
    bn = conv_block(p4, 1024)

    # Decoder with skip connections
    u4 = layers.Conv2DTranspose(512, 2, strides=2, padding='same')(bn)
    u4 = layers.concatenate([u4, c4])
    d4 = conv_block(u4, 512)

    u3 = layers.Conv2DTranspose(256, 2, strides=2, padding='same')(d4)
    u3 = layers.concatenate([u3, c3])
    d3 = conv_block(u3, 256)

    u2 = layers.Conv2DTranspose(128, 2, strides=2, padding='same')(d3)
    u2 = layers.concatenate([u2, c2])
    d2 = conv_block(u2, 128)

    u1 = layers.Conv2DTranspose(64, 2, strides=2, padding='same')(d2)
    u1 = layers.concatenate([u1, c1])
    d1 = conv_block(u1, 64)

    outputs = layers.Conv2D(n_classes, 1, activation='softmax')(d1)
    return Model(inputs, outputs, name='U-Net')

# ─────────────────────────────────────────────
# Synthetic LANE LINE dataset (thin lines → fine detail required)
# ─────────────────────────────────────────────

def make_lane_image_and_mask(size=128, line_width=2):
    """
    Background: random asphalt texture (uniform grey + noise)
    Class 1: thin lane line (2 pixels wide)
    """
    img = np.random.randint(70, 100, (size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.int32)

    # Add 2-3 lane lines
    n_lines = np.random.randint(2, 4)
    for _ in range(n_lines):
        if np.random.random() < 0.5:  # horizontal line
            row = np.random.randint(10, size - 10)
            img[row:row+line_width, :, :] = 230
            mask[row:row+line_width, :] = 1
        else:  # vertical line
            col = np.random.randint(10, size - 10)
            img[:, col:col+line_width, :] = 230
            mask[:, col:col+line_width] = 1

    return img.astype(np.float32) / 255.0, mask

N = 300
pairs = [make_lane_image_and_mask() for _ in range(N)]
X = np.stack([p[0] for p in pairs])
y = np.stack([p[1] for p in pairs])
sp = int(0.8 * len(X))
X_tr, X_val = X[:sp], X[sp:]; y_tr, y_val = y[:sp], y[sp:]

print(f"Lane dataset: X={X.shape}, y={y.shape}")
print(f"Foreground pixel ratio: {y_tr.mean():.4f} (lane lines are sparse)")

# ─────────────────────────────────────────────
# Train both architectures
# ─────────────────────────────────────────────

results = {}
EPOCHS = 15

for name, builder in [("Plain ED (no skip)", build_plain_ed),
                       ("U-Net (with skip)", build_unet)]:
    print(f"\n{'='*45}\nTraining: {name}\n{'='*45}")
    model = builder()
    if model is None:
        print("NOT IMPLEMENTED — skipping")
        continue

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.MeanIoU(num_classes=2)]
    )
    n_params = model.count_params()

    t0 = time.time()
    h = model.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                  epochs=EPOCHS, batch_size=16, verbose=0)
    elapsed = time.time() - t0

    val_loss = h.history['val_loss'][-1]
    val_acc = h.history['val_accuracy'][-1]
    # MeanIoU metric key varies — find it
    iou_key = next((k for k in h.history.keys() if 'val' in k and 'io_u' in k.lower()), None)
    val_iou = h.history[iou_key][-1] if iou_key else 0.0

    # Save prediction visualization
    pred = model.predict(X_val[:1], verbose=0)
    pred_mask = np.argmax(pred[0], axis=-1)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    axes[0].imshow(X_val[0]); axes[0].set_title('Input'); axes[0].axis('off')
    axes[1].imshow(y_val[0], cmap='gray'); axes[1].set_title('Ground Truth'); axes[1].axis('off')
    axes[2].imshow(pred_mask, cmap='gray'); axes[2].set_title(f'{name} Prediction'); axes[2].axis('off')
    safe_name = name.replace('(', '').replace(')', '').replace(' ', '_').replace('-', '_')
    plt.tight_layout()
    plt.savefig(f'outputs/lec12_a2_{safe_name}_prediction.png')
    plt.close()

    results[name] = dict(params=n_params, time_s=elapsed,
                          val_loss=val_loss, val_acc=val_acc, val_iou=val_iou)
    print(f"  Params: {n_params:,} | Time: {elapsed:.1f}s")
    print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val IoU: {val_iou:.4f}")

# ─────────────────────────────────────────────
# Comparison table
# ─────────────────────────────────────────────

print("\n" + "="*85)
print(f"{'Model':<22}|{'Params':>10}|{'Time':>8}|{'Val Loss':>10}|{'Val Acc':>10}|{'Val IoU':>10}")
print("-"*85)
for name, r in results.items():
    print(f"{name:<22}|{r['params']:>10,}|{r['time_s']:>7.1f}s|"
          f"{r['val_loss']:>10.4f}|{r['val_acc']:>10.4f}|{r['val_iou']:>10.4f}")
print("="*85)

# ─────────────────────────────────────────────
# Answer questions in comments
# ─────────────────────────────────────────────

# Q1: By how much did skip connections improve val_iou?
# A1: TODO

# Q2: Visually compare outputs/lec12_a2_*_prediction.png — which has sharper edges?
# A2: TODO

# Q3: For production lane detection, is U-Net worth the extra implementation complexity?
# A3: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Full comparison table
# IoU delta between U-Net and plain ED
# Verdict: which architecture for production lane detection?
# ─────────────────────────────────────────────
