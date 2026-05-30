# Lecture 06 — Assignment 1: Reproduce — Full Callback Stack on Driving Scene Classifier
# Task: Wire up all 4 callbacks on backbone_v1. Compare training WITH vs WITHOUT callbacks.
# Prior concepts: Lecture 5 (backbone_v1 architecture, model.fit(), training curves)
# Required metric: comparison table (epochs run, best val_acc, times LR reduced)

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
from datetime import datetime
import os

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("logs/lec06_a1", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Synthetic 4-class driving dataset
# (Same generator as Lecture 5 Assignment 3)
# ─────────────────────────────────────────────

def make_day_highway(n=1):
    imgs = np.random.randint(120, 180, (n, 64, 64, 3), dtype=np.uint8)
    imgs[:, 20:23, :, :] = 210; imgs[:, 40:43, :, :] = 210
    return imgs.astype(np.float32) / 255.0

def make_day_city(n=1):
    imgs = np.random.randint(100, 180, (n, 64, 64, 3), dtype=np.uint8)
    for i in range(n):
        for _ in range(5):
            r, c = np.random.randint(0, 50, 2)
            h, w = np.random.randint(5, 15, 2)
            imgs[i, r:r+h, c:c+w, :] = np.random.randint(50, 255, 3, dtype=np.uint8)
    return imgs.astype(np.float32) / 255.0

def make_night(n=1):
    imgs = np.random.randint(5, 50, (n, 64, 64, 3), dtype=np.uint8)
    for i in range(n):
        for _ in range(4):
            r, c = np.random.randint(10, 55, 2)
            imgs[i, r:r+3, c:c+3, :] = np.random.randint(180, 255, (3, 3, 3), dtype=np.uint8)
    return imgs.astype(np.float32) / 255.0

def make_parking(n=1):
    imgs = np.full((n, 64, 64, 3), 100, dtype=np.uint8)
    imgs += np.random.randint(-10, 10, (n, 64, 64, 3), dtype=np.int16).clip(0, 255).astype(np.uint8)
    for row in range(0, 64, 16): imgs[:, row:row+2, :, :] = 200
    for col in range(0, 64, 16): imgs[:, :, col:col+2, :] = 200
    return imgs.astype(np.float32) / 255.0

N = 100
makers = [make_day_highway, make_day_city, make_night, make_parking]
X_list, y_list = [], []
for label, maker in enumerate(makers):
    X_list.append(maker(N)); y_list.append(np.full(N, label, dtype=np.int32))
X = np.concatenate(X_list); y = np.concatenate(y_list)
idx = np.random.permutation(len(X)); X, y = X[idx], y[idx]
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]
print(f"Train: {X_train.shape}, Val: {X_val.shape}")

# ─────────────────────────────────────────────
# STEP 2: Build model factory (same architecture both runs)
# ─────────────────────────────────────────────

def build_model():
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(64, 64, 3)),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation='relu'),
        layers.Dense(4, activation='softmax'),
    ])
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# ─────────────────────────────────────────────
# STEP 3: Run A — No callbacks, 50 epochs
# ─────────────────────────────────────────────

print("\n" + "="*50)
print("RUN A: No callbacks (50 epochs)")
print("="*50)

model_a = build_model()
history_a = model_a.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    verbose=0
)
epochs_a = len(history_a.history['accuracy'])
final_val_acc_a = history_a.history['val_accuracy'][-1]
best_val_acc_a = max(history_a.history['val_accuracy'])
print(f"Epochs run: {epochs_a} | Final val acc: {final_val_acc_a:.4f} | Best val acc: {best_val_acc_a:.4f}")

# ─────────────────────────────────────────────
# STEP 4: Define callbacks
# ─────────────────────────────────────────────

def build_callbacks():
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return [
        ModelCheckpoint(
            filepath=f"checkpoints/backbone_v1_cb.{{epoch:02d}}-{{val_loss:.4f}}.keras",
            save_best_only=True,
            monitor='val_loss',
            mode='min',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-5,
            verbose=1
        ),
        TensorBoard(
            log_dir=f"logs/lec06_a1/{timestamp}",
            histogram_freq=1
        ),
    ]

# ─────────────────────────────────────────────
# STEP 5: Run B — With callbacks, max 50 epochs
# ─────────────────────────────────────────────

print("\n" + "="*50)
print("RUN B: With all 4 callbacks (max 50 epochs)")
print("="*50)

model_b = build_model()
callbacks_b = build_callbacks()
history_b = model_b.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    verbose=1,
    callbacks=callbacks_b
)
epochs_b = len(history_b.history['accuracy'])
final_val_acc_b = history_b.history['val_accuracy'][-1]
best_val_acc_b = max(history_b.history['val_accuracy'])
stopped_early = epochs_b < 50

# ─────────────────────────────────────────────
# STEP 6: List saved checkpoints
# ─────────────────────────────────────────────

checkpoints = [f for f in os.listdir("checkpoints") if "backbone_v1_cb" in f]
print(f"\nSaved checkpoints: {checkpoints}")

# ─────────────────────────────────────────────
# STEP 7: Print comparison table
# ─────────────────────────────────────────────

print("\n" + "="*70)
print(f"{'Run':<20} | {'Epochs':>7} | {'Final Val Acc':>14} | {'Best Val Acc':>13} | {'Stopped Early?':>14}")
print("-"*70)
print(f"{'No callbacks':<20} | {epochs_a:>7} | {final_val_acc_a:>14.4f} | {best_val_acc_a:>13.4f} | {'No':>14}")
print(f"{'With callbacks':<20} | {epochs_b:>7} | {final_val_acc_b:>14.4f} | {best_val_acc_b:>13.4f} | {str(stopped_early):>14}")
print("="*70)

# ─────────────────────────────────────────────
# STEP 8: Learning rate tracking
# Print epochs where LR was reduced (look for LR change in logs)
# ─────────────────────────────────────────────

# Hint: ReduceLROnPlateau prints "Epoch XX: ReduceLROnPlateau reducing learning rate..."
# Count how many times you see this message in the verbose output above.
# Alternatively, add a LambdaCallback to track LR per epoch:

lr_per_epoch = []
for i, lr in enumerate(history_b.history.get('lr', [])):
    lr_per_epoch.append((i+1, lr))

if lr_per_epoch:
    print("\nLearning rate per epoch (from history):")
    for ep, lr in lr_per_epoch:
        print(f"  Epoch {ep:02d}: LR = {lr:.6f}")
    reductions = sum(1 for i in range(1, len(lr_per_epoch)) if lr_per_epoch[i][1] < lr_per_epoch[i-1][1])
    print(f"Total LR reductions: {reductions}")
else:
    print("\nNote: 'lr' not in history. Add 'lr' to model compile metrics or check ReduceLROnPlateau verbose output above.")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Comparison table (both runs)
# List of checkpoint filenames saved
# Number of times LR was reduced
# Whether early stopping fired (yes/no + at which epoch)
# ─────────────────────────────────────────────
