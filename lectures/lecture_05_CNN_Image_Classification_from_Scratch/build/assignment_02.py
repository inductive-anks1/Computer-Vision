# Lecture 05 — Assignment 2: Modify & Experiment — Architecture Comparison
# Task: Compare Shallow / Standard / GAP architectures on the same driving dataset.
# Draws on: Lecture 3 (pooling), Lecture 4 (parameter counting), Lecture 5 (training).
# Required metric: printed table — Params | Train Time | Val Acc for all 3 architectures.

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import time
import os

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Reuse synthetic data from Assignment 1
# (Copy your data generation code here)
# ─────────────────────────────────────────────

def make_day_clear_image():
    img = np.random.randint(140, 220, (64, 64, 3), dtype=np.uint8)
    img[28:36, :, :] = np.random.randint(180, 230, (8, 64, 3), dtype=np.uint8)
    return img.astype(np.float32) / 255.0

def make_night_rainy_image():
    img = np.random.randint(10, 60, (64, 64, 3), dtype=np.uint8)
    for col in np.random.choice(64, 12, replace=False):
        img[:, col, :] = np.random.randint(60, 100, (64, 3), dtype=np.uint8)
    return img.astype(np.float32) / 255.0

N = 200
X = np.concatenate([
    np.stack([make_day_clear_image() for _ in range(N)]),
    np.stack([make_night_rainy_image() for _ in range(N)])
])
y = np.array([0] * N + [1] * N, dtype=np.float32)
idx = np.random.permutation(len(X))
X, y = X[idx], y[idx]
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

# ─────────────────────────────────────────────
# STEP 2: Define 3 architectures
# ─────────────────────────────────────────────

def build_shallow(input_shape=(64, 64, 3)):
    """Architecture A: 2 conv blocks only."""
    # TODO: Build 2-block CNN
    # Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Flatten -> Dense(1, sigmoid)
    model = models.Sequential([
        # --- YOUR CODE HERE ---
    ])
    return model

def build_standard(input_shape=(64, 64, 3)):
    """Architecture B: 4 conv blocks with Flatten + Dense."""
    # TODO: Same as Assignment 1 (copy your working code)
    model = models.Sequential([
        # --- YOUR CODE HERE ---
    ])
    return model

def build_gap(input_shape=(64, 64, 3)):
    """Architecture C: 4 conv blocks with GlobalAveragePooling2D instead of Flatten."""
    # TODO: Same 4 conv blocks, but replace Flatten + Dense(256) with:
    # layers.GlobalAveragePooling2D() -> Dense(1, sigmoid)
    model = models.Sequential([
        # --- YOUR CODE HERE ---
    ])
    return model

# ─────────────────────────────────────────────
# STEP 3: Train each architecture and record results
# ─────────────────────────────────────────────

architectures = {
    "Shallow": build_shallow,
    "Standard": build_standard,
    "GAP": build_gap,
}

results = {}

for name, builder in architectures.items():
    print(f"\n{'='*40}")
    print(f"Training: {name}")
    print(f"{'='*40}")

    model = builder()
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

    # Count parameters
    total_params = model.count_params()

    # Time the training
    t0 = time.time()
    history = model.fit(
        X_train, y_train,
        epochs=10,
        validation_data=(X_val, y_val),
        batch_size=32,
        verbose=0
    )
    elapsed = time.time() - t0

    val_acc = history.history['val_accuracy'][-1]
    results[name] = {
        "params": total_params,
        "train_time_s": elapsed,
        "val_acc": val_acc
    }
    print(f"  Params: {total_params:,} | Time: {elapsed:.1f}s | Val Acc: {val_acc:.4f}")

# ─────────────────────────────────────────────
# STEP 4: Print the comparison table
# ─────────────────────────────────────────────

print("\n" + "="*60)
print(f"{'Architecture':<15} | {'Params':>10} | {'Train Time':>12} | {'Val Acc':>8}")
print("-"*60)
for name, r in results.items():
    print(f"{name:<15} | {r['params']:>10,} | {r['train_time_s']:>10.1f}s | {r['val_acc']:>8.4f}")
print("="*60)

# ─────────────────────────────────────────────
# STEP 5: Answer these questions in comments below
# (Do not leave them blank — write at least 1 sentence each)
# ─────────────────────────────────────────────

# Q1: Which architecture has the fewest parameters?
# A1: TODO

# Q2: Which architecture has the highest val_accuracy?
# A2: TODO

# Q3: Why does the GAP version have far fewer parameters than Standard?
# Hint: Compare the tensor shape entering Dense in each case.
# A3: TODO

# Q4: For a real-time dashcam system (30fps inference), which architecture would you choose?
# Consider: accuracy vs. latency vs. memory usage.
# A4: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# The full printed table.
# Your architecture recommendation + 1 sentence justification.
# ─────────────────────────────────────────────
