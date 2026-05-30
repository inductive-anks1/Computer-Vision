# Lecture 06 — Assignment 4: Research — Measure Real Impact of Augmentation on backbone_v1
# Task: Compare backbone_v1 trained WITHOUT augmentation (L5) vs WITH augmentation (L6).
# Prior concepts: Lecture 5 (backbone_v1.h5, val_accuracy baseline), Lecture 6 (augmentation + callbacks)
# Required metric: comparison table (val_acc, overfitting gap, best checkpoint epoch)

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

from modules.backbone_v1 import DrivingSceneClassifier
from modules.augmentation import apply_driving_augmentation

CLASSES = ['day_highway', 'day_city', 'night', 'parking']

# ─────────────────────────────────────────────
# STEP 1: Rebuild dataset (same as Lecture 5 Assignment 3)
# ─────────────────────────────────────────────

def make_day_highway():
    img = np.random.randint(120, 180, (64, 64, 3), dtype=np.uint8)
    img[20:23, :, :] = 210; img[40:43, :, :] = 210; return img

def make_day_city():
    img = np.random.randint(100, 180, (64, 64, 3), dtype=np.uint8)
    for _ in range(5):
        r, c = np.random.randint(0, 50, 2)
        img[r:r+8, c:c+8, :] = np.random.randint(50, 255, 3, dtype=np.uint8)
    return img

def make_night():
    img = np.random.randint(5, 50, (64, 64, 3), dtype=np.uint8)
    for _ in range(4):
        r, c = np.random.randint(10, 55, 2)
        img[r:r+3, c:c+3, :] = np.random.randint(180, 255, (3, 3, 3), dtype=np.uint8)
    return img

def make_parking():
    img = np.full((64, 64, 3), 100, dtype=np.uint8)
    for row in range(0, 64, 16): img[row:row+2, :, :] = 200
    for col in range(0, 64, 16): img[:, col:col+2, :] = 200
    return img

makers_raw = [make_day_highway, make_day_city, make_night, make_parking]
N = 100
X_raw = np.concatenate([np.stack([m() for _ in range(N)]) for m in makers_raw])
y = np.concatenate([np.full(N, i, dtype=np.int32) for i in range(4)])
idx = np.random.permutation(len(X_raw)); X_raw, y = X_raw[idx], y[idx]
split = int(0.8 * len(X_raw))
X_tr_raw, X_val_raw = X_raw[:split], X_raw[split:]
y_tr, y_val = y[:split], y[split:]

X_tr_float = X_tr_raw.astype(np.float32) / 255.0
X_val_float = X_val_raw.astype(np.float32) / 255.0

# ─────────────────────────────────────────────
# STEP 2: Part A — Baseline from Lecture 5
# Load backbone_v1.h5 and evaluate (do NOT retrain)
# ─────────────────────────────────────────────

print("="*50)
print("PART A: Baseline — Lecture 5 backbone_v1 (no augmentation)")
print("="*50)

clf_baseline = DrivingSceneClassifier()
try:
    clf_baseline.load('checkpoints/backbone_v1.h5')
    loss_b, acc_b = clf_baseline.model.evaluate(X_val_float, y_val, verbose=0)
    print(f"Baseline val_accuracy: {acc_b:.4f}")

    # Confusion matrix
    probs_b = clf_baseline.model.predict(X_val_float, verbose=0)
    preds_b = np.argmax(probs_b, axis=1)
    cm_b = confusion_matrix(y_val, preds_b)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_b, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Confusion Matrix — Baseline (no aug)')
    plt.tight_layout()
    plt.savefig('outputs/cm_baseline.png')
    print("Saved: outputs/cm_baseline.png")

    # Overfitting estimate
    loss_tr_b, acc_tr_b = clf_baseline.model.evaluate(X_tr_float, y_tr, verbose=0)
    gap_b = acc_tr_b - acc_b
    print(f"Baseline train_acc={acc_tr_b:.4f}, val_acc={acc_b:.4f}, gap={gap_b:.4f}")

except Exception as e:
    print(f"Could not load backbone_v1.h5: {e}")
    print("Run Lecture 5 Assignment 3 first to create checkpoints/backbone_v1.h5")
    acc_b, gap_b, acc_tr_b = None, None, None

# ─────────────────────────────────────────────
# STEP 3: Part B — Retrain WITH augmentation + callbacks
# Apply driving augmentation to each training batch manually
# ─────────────────────────────────────────────

print("\n" + "="*50)
print("PART B: Retrain with augmentation + all callbacks")
print("="*50)

def augment_batch(X_batch_uint8):
    """Apply driving augmentation to a batch of uint8 BGR images."""
    augmented = []
    for img in X_batch_uint8:
        aug = apply_driving_augmentation(img, augmentations=('brightness', 'shadow', 'fog', 'flip'))
        augmented.append(aug.astype(np.float32) / 255.0)
    return np.stack(augmented)

callbacks_aug = [
    ModelCheckpoint(
        filepath="checkpoints/backbone_v1_aug_best.keras",
        save_best_only=True, monitor='val_loss', mode='min', verbose=1
    ),
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-5, verbose=1),
]

clf_aug = DrivingSceneClassifier()
clf_aug.build_model()

# Manual training loop to apply augmentation per batch
EPOCHS = 20
BATCH_SIZE = 32
n_batches = len(X_tr_raw) // BATCH_SIZE
history_aug = {'accuracy': [], 'val_accuracy': [], 'loss': [], 'val_loss': []}

# TODO: Implement manual augmented training loop
# For each epoch:
#   - shuffle training indices
#   - for each batch: augment_batch(X_tr_raw[batch_idx]) → float batch → model.train_on_batch()
#   - after all batches: evaluate on X_val_float, record metrics
# OR: use tf.data with .map() to apply augmentation lazily

# Simpler alternative: pre-augment the entire training set once per epoch simulation
# (not as rigorous as on-the-fly, but good enough for this exercise)

# For now, use a simple training loop with pre-augmented data:
X_tr_aug = augment_batch(X_tr_raw)  # augment once as a starting point
history_keras = clf_aug.model.fit(
    X_tr_aug, y_tr,
    validation_data=(X_val_float, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks_aug,
    verbose=1
)

epochs_run = len(history_keras.history['accuracy'])
acc_aug_tr = history_keras.history['accuracy'][-1]
acc_aug_val = history_keras.history['val_accuracy'][-1]
best_val_aug = max(history_keras.history['val_accuracy'])
best_epoch_aug = np.argmax(history_keras.history['val_accuracy']) + 1
gap_aug = acc_aug_tr - acc_aug_val

clf_aug.model.save('checkpoints/backbone_v1_aug.h5')
print("Saved: checkpoints/backbone_v1_aug.h5")

# ─────────────────────────────────────────────
# STEP 4: Part C — Print comparison table
# ─────────────────────────────────────────────

print("\n" + "="*65)
print(f"{'Metric':<30} | {'No Aug (L5)':>12} | {'With Aug (L6)':>14} | {'Delta':>8}")
print("-"*65)
if acc_b is not None:
    print(f"{'Val Accuracy':<30} | {acc_b:>12.4f} | {acc_aug_val:>14.4f} | {acc_aug_val-acc_b:>+8.4f}")
    print(f"{'Train Accuracy':<30} | {acc_tr_b:>12.4f} | {acc_aug_tr:>14.4f} | {acc_aug_tr-acc_tr_b:>+8.4f}")
    print(f"{'Overfitting Gap (tr-val)':<30} | {gap_b:>12.4f} | {gap_aug:>14.4f} | {gap_aug-gap_b:>+8.4f}")
    print(f"{'Best Val Epoch':<30} | {'N/A':>12} | {best_epoch_aug:>14} | {'N/A':>8}")
    print(f"{'Epochs Run':<30} | {'20':>12} | {epochs_run:>14} | {'N/A':>8}")
else:
    print(f"{'Val Accuracy (aug)':<30} | {'N/A':>12} | {acc_aug_val:>14.4f} | {'N/A':>8}")
    print("(Load backbone_v1.h5 from L5 A3 to see the full comparison)")
print("="*65)

# ─────────────────────────────────────────────
# STEP 5: Part D — Written analysis (fill in answers)
# ─────────────────────────────────────────────

# Q1: Did augmentation improve val_accuracy? By how much?
# A1: TODO

# Q2: Did augmentation reduce the overfitting gap?
#     (gap = train_acc - val_acc — smaller gap means less overfitting)
# A2: TODO

# Q3: Which of your 4 custom augmentations (rain, brightness, shadow, fog)
#     would be MOST important for a model trained only on daytime sunny images?
#     Justify your answer in terms of the self-driving deployment environment.
# A3: TODO

# Q4: Should augmentation be applied during inference (not just training)?
#     Consider: test-time augmentation (TTA) — run inference 10 times on augmented versions
#     of the same image and average predictions. Is this a good idea?
# A4: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Full comparison table (Part C)
# One-sentence answer to Q4 (augmentation at inference time)
# ─────────────────────────────────────────────
