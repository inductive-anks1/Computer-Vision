# Lecture 12 — Assignment 4: Research — U-Net Paper + IoU/Dice + Class Imbalance
# Task: Read paper. Implement IoU and Dice from scratch. Run class-imbalance experiment.
# Self-driving use case: Pedestrian segmentation (extreme class imbalance — ~2% of pixels)

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# PART A: Read the U-Net paper FIRST
# URL: https://arxiv.org/abs/1505.04597
# Mandatory sections:
#   - Section 1 (Introduction)
#   - Section 2 (Network Architecture + Figure 1)
#   - Section 3 (Training — including weighted cross-entropy formula)
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# PART B: Implement IoU and Dice from scratch
# ─────────────────────────────────────────────

def iou_score(y_true, y_pred, num_classes, epsilon=1e-7):
    """
    Per-class IoU + mean IoU.

    y_true: integer array (H, W) or (N, H, W) of true class IDs
    y_pred: integer array, same shape as y_true
    """
    # TODO: For each class c:
    #   intersection = ((y_true == c) & (y_pred == c)).sum()
    #   union        = ((y_true == c) | (y_pred == c)).sum()
    #   iou_c        = intersection / (union + epsilon)
    # Return dict {0: iou0, 1: iou1, ..., 'mean': mean_iou}

    ious = {}
    # --- YOUR CODE HERE ---
    return ious

def dice_score(y_true, y_pred, num_classes, epsilon=1e-7):
    """
    Per-class Dice = 2 × |pred ∩ gt| / (|pred| + |gt|)
    """
    # TODO:
    # For each class c:
    #   intersection = ((y_true == c) & (y_pred == c)).sum()
    #   pred_card    = (y_pred == c).sum()
    #   true_card    = (y_true == c).sum()
    #   dice_c       = 2 * intersection / (pred_card + true_card + epsilon)

    dices = {}
    # --- YOUR CODE HERE ---
    return dices

# ─────────────────────────────────────────────
# Verify implementations on synthetic cases
# ─────────────────────────────────────────────

print("=" * 60)
print("PART B: IoU/Dice verification on synthetic cases")
print("=" * 60)

# Case 1: Perfect prediction (IoU and Dice should both be 1.0)
y_true = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
y_pred = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
iou_perfect = iou_score(y_true, y_pred, num_classes=2)
dice_perfect = dice_score(y_true, y_pred, num_classes=2)
print(f"\nCase 1 — Perfect prediction:")
print(f"  IoU per class: {iou_perfect}")
print(f"  Dice per class: {dice_perfect}")
print(f"  Expected: all 1.0")

# Case 2: All zeros prediction (foreground IoU = 0)
y_true = np.array([[0, 0, 1, 1], [0, 1, 1, 1]])
y_pred = np.array([[0, 0, 0, 0], [0, 0, 0, 0]])
iou_all_zero = iou_score(y_true, y_pred, num_classes=2)
dice_all_zero = dice_score(y_true, y_pred, num_classes=2)
print(f"\nCase 2 — All zeros prediction:")
print(f"  IoU per class: {iou_all_zero}")
print(f"  Expected: class 1 IoU = 0 (no foreground predicted)")

# Case 3: 50% overlap (IoU = 1/3, Dice = 1/2)
# Predict 2 of 4 foreground correctly, 0 false positives
y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
y_pred = np.array([1, 1, 0, 0, 0, 0, 0, 0])
iou_half = iou_score(y_true, y_pred, num_classes=2)
dice_half = dice_score(y_true, y_pred, num_classes=2)
print(f"\nCase 3 — 50% overlap on foreground:")
print(f"  IoU per class: {iou_half}")
print(f"  Expected: IoU class 1 = 2/4 = 0.5 (intersection=2, union=4)")
print(f"  Dice per class: {dice_half}")
print(f"  Expected: Dice class 1 = 2*2 / (2 + 4) = 4/6 = 0.667")

# ─────────────────────────────────────────────
# PART C: Class Imbalance Experiment
# Pedestrian segmentation — pedestrians are ~2% of pixels.
# Train with standard CE vs weighted CE; show the dramatic difference.
# ─────────────────────────────────────────────

def make_pedestrian_image_and_mask(size=64):
    """
    Highly imbalanced: 98% background, 2% pedestrian.
    Pedestrian = small vertical bright blob.
    """
    img = np.random.randint(70, 130, (size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.int32)

    if np.random.random() > 0.2:  # 80% of images have a pedestrian
        ped_x = np.random.randint(5, size - 5)
        ped_y = np.random.randint(5, size - 15)
        img[ped_y:ped_y+12, ped_x:ped_x+3, :] = np.array([220, 220, 50], dtype=np.uint8)
        mask[ped_y:ped_y+12, ped_x:ped_x+3] = 1

    return img.astype(np.float32) / 255.0, mask

N = 400
pairs = [make_pedestrian_image_and_mask() for _ in range(N)]
X = np.stack([p[0] for p in pairs])
y = np.stack([p[1] for p in pairs])

ped_pct = 100 * (y == 1).sum() / y.size
print(f"\n\nDataset class distribution:")
print(f"  Background: {100 - ped_pct:.2f}%")
print(f"  Pedestrian: {ped_pct:.2f}%")

sp = int(0.8 * len(X))
X_tr, X_val = X[:sp], X[sp:]
y_tr, y_val = y[:sp], y[sp:]

# Build small U-Net (smaller for speed)
def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    return x

def build_small_unet(input_shape=(64, 64, 3), n_classes=2):
    inp = tf.keras.Input(shape=input_shape)
    c1 = conv_block(inp, 16); p1 = layers.MaxPooling2D(2)(c1)
    c2 = conv_block(p1, 32);  p2 = layers.MaxPooling2D(2)(c2)
    bn = conv_block(p2, 64)
    u2 = layers.Conv2DTranspose(32, 2, strides=2, padding='same')(bn)
    u2 = layers.concatenate([u2, c2]); d2 = conv_block(u2, 32)
    u1 = layers.Conv2DTranspose(16, 2, strides=2, padding='same')(d2)
    u1 = layers.concatenate([u1, c1]); d1 = conv_block(u1, 16)
    out = layers.Conv2D(n_classes, 1, activation='softmax')(d1)
    return Model(inp, out, name='Small-UNet')

# Configuration A: standard CE
print("\n" + "="*45 + "\nTraining with STANDARD cross-entropy\n" + "="*45)
model_a = build_small_unet()
model_a.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                 loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model_a.fit(X_tr, y_tr, validation_split=0.2, epochs=10, batch_size=16, verbose=0)
pred_a = np.argmax(model_a.predict(X_val, verbose=0), axis=-1)

ious_a = iou_score(y_val, pred_a, num_classes=2)
pixel_acc_a = (pred_a == y_val).mean()
ped_recall_a = ((pred_a == 1) & (y_val == 1)).sum() / ((y_val == 1).sum() + 1e-7)

# Configuration B: weighted CE
print("\n" + "="*45 + "\nTraining with WEIGHTED cross-entropy (w_ped=49)\n" + "="*45)
model_b = build_small_unet()

# Use class_weight (Keras supports it for sparse targets via sample_weight)
sample_weights = np.ones_like(y_tr, dtype=np.float32)
sample_weights[y_tr == 1] = 49.0  # pedestrian pixels get 49x weight

model_b.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                 loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model_b.fit(X_tr, y_tr, sample_weight=sample_weights,
             validation_split=0.2, epochs=10, batch_size=16, verbose=0)
pred_b = np.argmax(model_b.predict(X_val, verbose=0), axis=-1)

ious_b = iou_score(y_val, pred_b, num_classes=2)
pixel_acc_b = (pred_b == y_val).mean()
ped_recall_b = ((pred_b == 1) & (y_val == 1)).sum() / ((y_val == 1).sum() + 1e-7)

# Print comparison
print("\n" + "="*90)
print(f"{'Loss':<28}|{'Pixel Acc':>11}|{'mIoU':>8}|{'Ped IoU':>10}|{'Ped Recall':>12}")
print("-"*90)
print(f"{'Cross-entropy (vanilla)':<28}|{pixel_acc_a:>11.4f}|{ious_a.get('mean', 0):>8.4f}|"
      f"{ious_a.get(1, 0):>10.4f}|{ped_recall_a:>12.4f}")
print(f"{'Weighted CE (w_ped=49)':<28}|{pixel_acc_b:>11.4f}|{ious_b.get('mean', 0):>8.4f}|"
      f"{ious_b.get(1, 0):>10.4f}|{ped_recall_b:>12.4f}")
print("="*90)

# ─────────────────────────────────────────────
# PART D: Written analysis
# ─────────────────────────────────────────────

# D1: Why does U-Net use CONCATENATION for skip connections (instead of ADDITION)?
# A1: TODO (hint: more expressive — the network LEARNS how to combine the two streams via post-concat conv)

# D2: Original paper uses padding='valid' + center crop. Modern impls use padding='same'.
#     What's the trade-off?
# A2: TODO

# D3: For pedestrian segmentation with extreme class imbalance, what 3 techniques
#     would you combine?
#     1) TODO
#     2) TODO
#     3) TODO

# D4: A 19-class Cityscapes model on 2048×1024 input.
#     How many softmax-normalized values does the model produce per image?
#     Show your calculation.
# A4: TODO  (hint: 2048 × 1024 × 19 = ???)

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# IoU/Dice verification on 3 synthetic cases (perfect, all-zero, 50%-overlap)
# Class imbalance comparison table
# Answers to D1-D4
# ─────────────────────────────────────────────
