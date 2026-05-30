# Lecture 07 — Assignment 2: Experiment — Scaled AlexNet vs LeNet vs backbone_v1
# Task: Implement scaled-down AlexNet for 64×64 input. Compare 3 architectures on 4-class driving.
# Prior concepts: Lecture 5 (backbone_v1), Lecture 6 (callbacks+augmentation), Lecture 4 (params)
# Required metric: full comparison table (params, time, val_acc, gap, efficiency)

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import time
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: 4-class driving dataset (from Lecture 5)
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

N = 100
makers = [make_day_highway, make_day_city, make_night, make_parking]
X_raw = np.concatenate([np.stack([m() for _ in range(N)]) for m in makers])
y = np.concatenate([np.full(N, i, dtype=np.int32) for i in range(4)])
idx = np.random.permutation(len(X_raw)); X_raw, y = X_raw[idx], y[idx]
split = int(0.8 * len(X_raw))
X_tr_raw, X_val = X_raw[:split], X_raw[split:].astype(np.float32) / 255.0
y_tr, y_val = y[:split], y[split:]

# Augmentation generator (Lecture 6)
datagen = ImageDataGenerator(
    rescale=1./255, horizontal_flip=True, rotation_range=10,
    width_shift_range=0.1, zoom_range=0.1, brightness_range=[0.7, 1.3]
)
train_gen = datagen.flow(X_tr_raw, y_tr, batch_size=32)

callbacks_std = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-5),
]

# ─────────────────────────────────────────────
# STEP 2: Architecture A — LeNet adapted for 64×64 RGB
# ─────────────────────────────────────────────

def build_lenet_rgb(input_shape=(64, 64, 3), n_classes=4):
    """
    LeNet-5 adapted for 64×64 RGB input.
    Uses tanh activations and AvgPool (original LeNet design).
    """
    # TODO: Build adapted LeNet
    # Conv2D(6, 5×5, tanh) → AveragePooling2D(2×2) →
    # Conv2D(16, 5×5, tanh) → AveragePooling2D(2×2) →
    # Flatten → Dense(120, tanh) → Dense(84, tanh) → Dense(n_classes, softmax)
    model = models.Sequential([
        # --- YOUR CODE HERE ---
    ])
    return model

# ─────────────────────────────────────────────
# STEP 3: Architecture B — Scaled AlexNet for 64×64
# ─────────────────────────────────────────────

def build_alexnet_scaled(input_shape=(64, 64, 3), n_classes=4):
    """
    AlexNet design philosophy adapted for 64×64 input.
    Key elements: large→small kernel progression, MaxPool, Dropout in FC layers.

    Architecture:
      Conv1: Conv2D(32, 5×5, stride=2, relu, valid) + MaxPool(3×3, s=2)
      Conv2: Conv2D(64, 3×3, relu, same)            + MaxPool(3×3, s=2)
      Conv3: Conv2D(128, 3×3, relu, same)
      Conv4: Conv2D(128, 3×3, relu, same)
      Conv5: Conv2D(64, 3×3, relu, same)            + MaxPool(2×2, s=2)
      Flatten
      FC6:   Dense(512, relu) + Dropout(0.5)
      FC7:   Dense(256, relu) + Dropout(0.5)
      Out:   Dense(n_classes, softmax)
    """
    # TODO: Build scaled AlexNet
    # Remember: Dropout goes AFTER Dense, with rate=0.5
    model = models.Sequential([
        # --- YOUR CODE HERE ---
    ])
    return model

# ─────────────────────────────────────────────
# STEP 4: Architecture C — backbone_v1 (from Lecture 5)
# ─────────────────────────────────────────────

def build_backbone_v1(input_shape=(64, 64, 3), n_classes=4):
    """Same architecture as Lecture 5 Assignment 3."""
    return models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation='relu'),
        layers.Dense(n_classes, activation='softmax'),
    ])

# ─────────────────────────────────────────────
# STEP 5: Run all 3 architectures
# ─────────────────────────────────────────────

architectures = {
    "LeNet (adapted)": build_lenet_rgb,
    "Scaled AlexNet":  build_alexnet_scaled,
    "backbone_v1(L5)": build_backbone_v1,
}

results = {}
EPOCHS = 20

for name, builder in architectures.items():
    print(f"\n{'='*50}\nTraining: {name}\n{'='*50}")
    model = builder()
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    # Print parameter count
    n_params = model.count_params()
    print(f"Parameters: {n_params:,}")

    t0 = time.time()
    h = model.fit(
        train_gen,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks_std,
        verbose=0
    )
    elapsed = time.time() - t0

    train_acc = h.history['accuracy'][-1]
    val_acc   = h.history['val_accuracy'][-1]
    best_val  = max(h.history['val_accuracy'])
    gap       = train_acc - val_acc
    epochs_run = len(h.history['accuracy'])
    efficiency = best_val / (n_params / 1e6)  # val_acc per million params

    results[name] = dict(params=n_params, time_s=elapsed, train_acc=train_acc,
                         val_acc=val_acc, best_val=best_val, gap=gap,
                         epochs=epochs_run, efficiency=efficiency)
    print(f"  Params={n_params:,} | Epochs={epochs_run} | BestVal={best_val:.4f} | Gap={gap:.4f}")

# ─────────────────────────────────────────────
# STEP 6: Print comparison table
# ─────────────────────────────────────────────

print("\n" + "="*95)
print(f"{'Architecture':<20}|{'Params':>10}|{'Time':>8}|{'Train':>7}|{'Val':>7}|{'Best':>7}|{'Gap':>7}|{'Eff':>7}")
print("-"*95)
for name, r in results.items():
    print(f"{name:<20}|{r['params']:>10,}|{r['time_s']:>7.1f}s|"
          f"{r['train_acc']:>7.4f}|{r['val_acc']:>7.4f}|{r['best_val']:>7.4f}|"
          f"{r['gap']:>7.4f}|{r['efficiency']:>7.2f}")
print("="*95)
print("Efficiency = best_val_accuracy / (params in millions)")

# ─────────────────────────────────────────────
# STEP 7: Answer these in comments
# ─────────────────────────────────────────────

# Q1: Does AlexNet's Dropout(0.5) reduce the overfitting gap vs LeNet (no dropout)?
# A1: TODO — compare 'gap' column

# Q2: Which architecture gives the best val_accuracy per parameter (efficiency column)?
# A2: TODO

# Q3: For an embedded self-driving system (Raspberry Pi, <1ms inference budget):
#     Rank the 3 architectures by suitability. Consider: params, speed, accuracy.
# A3: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Full comparison table
# Efficiency metric for each architecture
# Answer to Q3 (which you'd use in an embedded system + 1 sentence justification)
# ─────────────────────────────────────────────
