# Lecture 07 — Assignment 1: Reproduce — LeNet-5 for Road Sign Digit Recognition
# Task: Implement exact LeNet-5 architecture. Verify every parameter count manually.
# Task: Train on synthetic speed-limit digit data (4 classes: 30/50/60/80 km/h)
# Prior concepts: Lecture 4 (parameter counting), Lecture 5 (training pipeline)
# Required metric: full parameter table + val_accuracy + 4 inference results

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Synthetic road sign digit dataset
# 4 classes → speed limits: 0="30", 1="50", 2="60", 3="80"
# Each image: 32×32×1 grayscale (as LeNet expects)
# ─────────────────────────────────────────────

def make_sign_30():
    """Dark background, single curved blob on right — digit "3" style."""
    img = np.zeros((32, 32), dtype=np.uint8)
    img[8:24, 14:22] = np.random.randint(180, 255, (16, 8), dtype=np.uint8)
    img[14:18, 8:14] = np.random.randint(150, 220, (4, 6), dtype=np.uint8)
    return img + np.random.randint(0, 30, (32, 32), dtype=np.uint8)

def make_sign_50():
    """Horizontal bar on top + vertical left stroke — digit "5" style."""
    img = np.zeros((32, 32), dtype=np.uint8)
    img[6:10, 8:24] = np.random.randint(180, 255, (4, 16), dtype=np.uint8)   # top bar
    img[6:18, 8:12] = np.random.randint(180, 255, (12, 4), dtype=np.uint8)   # left vertical
    img[15:20, 8:24] = np.random.randint(180, 255, (5, 16), dtype=np.uint8)  # middle bar
    return img + np.random.randint(0, 30, (32, 32), dtype=np.uint8)

def make_sign_60():
    """Circular blob — digit "6" style."""
    img = np.zeros((32, 32), dtype=np.uint8)
    for r in range(32):
        for c in range(32):
            if (r - 18)**2 + (c - 16)**2 < 64:
                img[r, c] = np.random.randint(180, 255)
    img[6:14, 12:20] = np.random.randint(120, 180, (8, 8), dtype=np.uint8)
    return img + np.random.randint(0, 30, (32, 32), dtype=np.uint8)

def make_sign_80():
    """Two stacked ovals — digit "8" style."""
    img = np.zeros((32, 32), dtype=np.uint8)
    for r in range(32):
        for c in range(32):
            if (r - 10)**2 + (c - 16)**2 < 36:
                img[r, c] = np.random.randint(180, 255)
            if (r - 22)**2 + (c - 16)**2 < 36:
                img[r, c] = np.random.randint(180, 255)
    return img + np.random.randint(0, 30, (32, 32), dtype=np.uint8)

makers = [make_sign_30, make_sign_50, make_sign_60, make_sign_80]
SPEED_LIMITS = [30, 50, 60, 80]
N = 200

X_list, y_list = [], []
for label, maker in enumerate(makers):
    imgs = np.stack([maker() for _ in range(N)])
    imgs = (imgs.astype(np.float32) / 255.0)[..., np.newaxis]  # (N, 32, 32, 1)
    X_list.append(imgs)
    y_list.append(np.full(N, label, dtype=np.int32))

X = np.concatenate(X_list)
y = np.concatenate(y_list)
idx = np.random.permutation(len(X)); X, y = X[idx], y[idx]
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]
print(f"Dataset: {X.shape} | Classes: {SPEED_LIMITS}")

# Visualize one sample per class
fig, axes = plt.subplots(1, 4, figsize=(10, 3))
for i, (maker, limit) in enumerate(zip(makers, SPEED_LIMITS)):
    sample = maker().astype(np.float32) / 255.0
    axes[i].imshow(sample, cmap='gray'); axes[i].set_title(f'{limit} km/h'); axes[i].axis('off')
plt.suptitle('Synthetic Speed Limit Sign Crops (32×32 grayscale)')
plt.tight_layout(); plt.savefig('outputs/lec07_sign_samples.png')
plt.show()

# ─────────────────────────────────────────────
# STEP 2: Build exact LeNet-5
# Architecture:
#   C1: Conv2D(6, 5×5, tanh, valid)  → (28, 28, 6)
#   S2: AveragePooling2D(2×2, s=2)   → (14, 14, 6)
#   C3: Conv2D(16, 5×5, tanh, valid) → (10, 10, 16)
#   S4: AveragePooling2D(2×2, s=2)   → (5, 5, 16)
#   C5: Conv2D(120, 5×5, tanh, valid)→ (1, 1, 120)
#   Flatten                           → 120
#   F6: Dense(84, tanh)
#   Out: Dense(4, softmax)
# ─────────────────────────────────────────────

def build_lenet5(input_shape=(32, 32, 1), n_classes=4):
    # TODO: Build the exact LeNet-5 architecture above using models.Sequential
    # Use activation='tanh' for all hidden layers
    # Use AveragePooling2D (not MaxPooling) — this is the original LeNet design
    # Use padding='valid' for all conv layers (no padding)
    model = models.Sequential([
        # --- YOUR CODE HERE ---
        # Hint: layers.Conv2D(6, (5,5), activation='tanh', input_shape=input_shape, padding='valid')
        # Hint: layers.AveragePooling2D(pool_size=(2,2), strides=2)
        # ... repeat for C3, S4, C5
        # Hint: layers.Flatten()
        # Hint: layers.Dense(84, activation='tanh')
        # Hint: layers.Dense(n_classes, activation='softmax')
    ])
    return model

lenet = build_lenet5()
lenet.summary()

# ─────────────────────────────────────────────
# STEP 3: Manually verify parameter counts
# Fill in the expected column yourself using:
#   Conv2D: N × (k×k×C_in + 1)
#   Dense:  (in + 1) × out
# ─────────────────────────────────────────────

expected_params = {
    "C1 Conv2D(6,5×5,C_in=1)":   None,  # TODO: 6 × (5×5×1 + 1)
    "S2 AvgPool":                  0,
    "C3 Conv2D(16,5×5,C_in=6)":  None,  # TODO: 16 × (5×5×6 + 1)
    "S4 AvgPool":                  0,
    "C5 Conv2D(120,5×5,C_in=16)": None,  # TODO: 120 × (5×5×16 + 1)
    "F6 Dense(84,in=120)":        None,  # TODO: (120+1) × 84
    "Out Dense(4,in=84)":         None,  # TODO: (84+1) × 4
}

print("\n--- Parameter Verification Table ---")
print(f"{'Layer':<28} | {'Expected':>10} | {'Verify in summary'}")
print("-"*55)
for layer_name, expected in expected_params.items():
    print(f"{layer_name:<28} | {str(expected):>10} | ← check model.summary()")
total = sum(v for v in expected_params.values() if v is not None)
print(f"\nExpected total: {total} (target: ~61,706)")

# ─────────────────────────────────────────────
# STEP 4: Compile and train
# ─────────────────────────────────────────────

lenet.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

history = lenet.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32,
    verbose=1,
    callbacks=[
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint('checkpoints/lenet_sign.h5', save_best_only=True, monitor='val_loss', verbose=0),
    ]
)

best_val_acc = max(history.history['val_accuracy'])
final_val_acc = history.history['val_accuracy'][-1]
print(f"\nBest val_accuracy:  {best_val_acc:.4f}")
print(f"Final val_accuracy: {final_val_acc:.4f}")

# ─────────────────────────────────────────────
# STEP 5: Inference on 4 test images (one per class)
# ─────────────────────────────────────────────

print("\n--- Inference Results ---")
for label, maker in enumerate(makers):
    test_img = maker().astype(np.float32) / 255.0
    test_img = test_img[np.newaxis, :, :, np.newaxis]  # (1, 32, 32, 1)
    probs = lenet.predict(test_img, verbose=0)[0]
    pred_class = np.argmax(probs)
    confidence = probs[pred_class]
    correct = "✓" if pred_class == label else "✗"
    print(f"  True: {SPEED_LIMITS[label]:3d} km/h → Predicted: {SPEED_LIMITS[pred_class]:3d} km/h "
          f"(confidence: {confidence:.4f}) {correct}")

# ─────────────────────────────────────────────
# STEP 6: Training curves
# ─────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(history.history['accuracy'], label='train')
axes[0].plot(history.history['val_accuracy'], label='val')
axes[0].set_title('LeNet-5 — Sign Digit Accuracy'); axes[0].legend()
axes[1].plot(history.history['loss'], label='train')
axes[1].plot(history.history['val_loss'], label='val')
axes[1].set_title('LeNet-5 — Loss'); axes[1].legend()
plt.tight_layout(); plt.savefig('outputs/lec07_lenet_curves.png')
print("\nSaved: outputs/lec07_lenet_curves.png")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Full parameter table (Expected column filled in)
# val_accuracy = X.XX
# 4 inference results (true vs predicted vs confidence)
# ─────────────────────────────────────────────
