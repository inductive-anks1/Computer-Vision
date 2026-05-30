# Lecture 06 — Assignment 2: Ablation — Augmentation Impact Study
# Task: Train backbone_v1 5 times with progressively more augmentation. Measure val_accuracy and overfitting.
# Prior concepts: Lecture 2 (pixel values, normalization), Lecture 4 (RGB channels), Lecture 5 (training pipeline)
# Required metric: printed 5-row comparison table with train_acc, val_acc, gap

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Synthetic driving dataset (4 classes)
# The raw images (uint8, unscaled) — generator will handle rescaling
# ─────────────────────────────────────────────

def make_day_highway():
    img = np.random.randint(120, 180, (64, 64, 3), dtype=np.uint8)
    img[20:23, :, :] = 210; img[40:43, :, :] = 210
    return img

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
y_raw = np.concatenate([np.full(N, i, dtype=np.int32) for i in range(4)])
idx = np.random.permutation(len(X_raw)); X_raw, y_raw = X_raw[idx], y_raw[idx]
split = int(0.8 * len(X_raw))
X_tr_raw, X_val_raw = X_raw[:split], X_raw[split:]
y_tr, y_val = y_raw[:split], y_raw[split:]

# ─────────────────────────────────────────────
# STEP 2: Model factory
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
# STEP 3: Define 5 augmentation experiments
# ─────────────────────────────────────────────

# Note on brightness_range: connects to Lecture 4 — brightness_range directly
# multiplies all R, G, B channels, simulating day/night variation.
# After horizontal_flip, channel-wise meaning is preserved (Lecture 4: RGB depth rule).

experiments = [
    {
        "name": "A — none",
        "config": dict(rescale=1./255),
    },
    {
        "name": "B — +h_flip",
        "config": dict(rescale=1./255, horizontal_flip=True),
    },
    {
        "name": "C — +rotation",
        "config": dict(rescale=1./255, horizontal_flip=True, rotation_range=10),
    },
    {
        "name": "D — +shift+zoom",
        "config": dict(rescale=1./255, horizontal_flip=True, rotation_range=10,
                       width_shift_range=0.1, height_shift_range=0.1, zoom_range=0.1),
    },
    {
        "name": "E — full stack",
        "config": dict(rescale=1./255, horizontal_flip=True, rotation_range=10,
                       width_shift_range=0.1, height_shift_range=0.1, zoom_range=0.1,
                       shear_range=0.1, brightness_range=[0.6, 1.4]),
    },
]

# Validation datagen: NEVER augment validation (only rescale)
val_datagen = ImageDataGenerator(rescale=1./255)
X_val_float = X_val_raw.astype(np.float32) / 255.0

# ─────────────────────────────────────────────
# STEP 4: Run all experiments
# ─────────────────────────────────────────────

results = []

for exp in experiments:
    print(f"\n{'='*50}")
    print(f"Experiment: {exp['name']}")
    print(f"{'='*50}")

    model = build_model()

    # TODO: Create ImageDataGenerator with exp['config'] and flow training data
    # datagen = ImageDataGenerator(**exp['config'])
    # train_gen = datagen.flow(X_tr_raw, y_tr, batch_size=32)
    # history = model.fit(train_gen, epochs=20, validation_data=(X_val_float, y_val), verbose=0)

    # Placeholder until you fill in the TODO:
    datagen = ImageDataGenerator(**exp['config'])
    train_gen = datagen.flow(X_tr_raw, y_tr, batch_size=32)
    history = model.fit(train_gen, epochs=20, validation_data=(X_val_float, y_val), verbose=0)

    train_acc = history.history['accuracy'][-1]
    val_acc = history.history['val_accuracy'][-1]
    gap = train_acc - val_acc

    results.append({
        "name": exp["name"],
        "train_acc": train_acc,
        "val_acc": val_acc,
        "gap": gap
    })
    print(f"  train_acc={train_acc:.4f} | val_acc={val_acc:.4f} | gap={gap:.4f}")

# ─────────────────────────────────────────────
# STEP 5: Print comparison table
# ─────────────────────────────────────────────

print("\n" + "="*75)
print(f"{'Experiment':<22} | {'Train Acc':>10} | {'Val Acc':>8} | {'Gap (overfit)':>14}")
print("-"*75)
for r in results:
    print(f"{r['name']:<22} | {r['train_acc']:>10.4f} | {r['val_acc']:>8.4f} | {r['gap']:>14.4f}")
print("="*75)

best_exp = max(results, key=lambda x: x['val_acc'])
least_overfit = min(results, key=lambda x: x['gap'])
print(f"\nBest val_acc: {best_exp['name']} ({best_exp['val_acc']:.4f})")
print(f"Least overfit: {least_overfit['name']} (gap={least_overfit['gap']:.4f})")

# ─────────────────────────────────────────────
# STEP 6: Answer these in comments (required)
# ─────────────────────────────────────────────

# Q1: Which single augmentation reduced overfitting (gap) the most?
# A1: TODO

# Q2: Did any augmentation HURT val_accuracy? If yes, which and why?
# Hint: too much augmentation on a tiny synthetic dataset can make training harder than the val set.
# A2: TODO

# Q3: For traffic sign classification (stop sign vs yield vs speed limit),
#     which augmentation from this list would you DISABLE? Why?
# Hint: recall Lecture 4 — signs have specific colour/shape semantics per channel.
# A3: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# The full 5-row comparison table
# Name of best val_accuracy experiment + value
# Answer to Q3 (1 sentence)
# ─────────────────────────────────────────────
