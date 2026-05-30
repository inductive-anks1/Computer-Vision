# Lecture 05 — Assignment 1: Reproduce — 4-Block CNN for Driving Scene Classification
# Task: Build a 4-block CNN classifier from scratch using Keras Sequential API.
# Classes: day_clear vs night_rainy (binary, sigmoid output).
# No internet downloads — use synthetic NumPy-generated images.
# Required metric: val_accuracy after 10 epochs, printed model.summary(), 2 inference results.

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Generate synthetic driving images
# ─────────────────────────────────────────────

def make_day_clear_image():
    """Bright image, mean pixel ~180, random variation."""
    img = np.random.randint(140, 220, (64, 64, 3), dtype=np.uint8)
    # Add a light grey road stripe in the center
    img[28:36, :, :] = np.random.randint(180, 230, (8, 64, 3), dtype=np.uint8)
    return img.astype(np.float32) / 255.0

def make_night_rainy_image():
    """Dark image, mean pixel ~40, vertical rain streaks."""
    img = np.random.randint(10, 60, (64, 64, 3), dtype=np.uint8)
    # Add vertical rain streaks
    for col in np.random.choice(64, 12, replace=False):
        img[:, col, :] = np.random.randint(60, 100, (64, 3), dtype=np.uint8)
    return img.astype(np.float32) / 255.0

N_PER_CLASS = 200
X = np.concatenate([
    np.stack([make_day_clear_image() for _ in range(N_PER_CLASS)]),
    np.stack([make_night_rainy_image() for _ in range(N_PER_CLASS)])
])
y = np.array([0] * N_PER_CLASS + [1] * N_PER_CLASS, dtype=np.float32)

# Shuffle
idx = np.random.permutation(len(X))
X, y = X[idx], y[idx]

split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

print(f"Train: {X_train.shape}, Val: {X_val.shape}")

# ─────────────────────────────────────────────
# STEP 2: Build the 4-block CNN
# Architecture to match EXACTLY:
#   Conv2D(32, 3x3, relu) -> MaxPool(2,2)
#   Conv2D(64, 3x3, relu) -> MaxPool(2,2)
#   Conv2D(128, 3x3, relu) -> MaxPool(2,2)
#   Conv2D(128, 3x3, relu) -> MaxPool(2,2)
#   Flatten -> Dense(256, relu) -> Dense(1, sigmoid)
# ─────────────────────────────────────────────

def build_4block_cnn(input_shape=(64, 64, 3)):
    # TODO: Build the model using models.Sequential()
    # Add layers in the order described above
    # Return the model (do not compile inside this function)
    model = models.Sequential([
        # --- YOUR CODE HERE ---
        # Hint: layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape)
        # Hint: layers.MaxPooling2D(2, 2)
        # ... repeat for 64, 128, 128
        # Hint: layers.Flatten()
        # Hint: layers.Dense(256, activation='relu')
        # Hint: layers.Dense(1, activation='sigmoid')
    ])
    return model

model = build_4block_cnn()
model.summary()

# ─────────────────────────────────────────────
# STEP 3: Manually verify parameter count
# For Conv2D(32, 3x3) on RGB input:
# params = 32 × (3×3×3 + 1) = 32 × 28 = ???
# Fill in the expected values and compare to model.summary()
# ─────────────────────────────────────────────

expected = {
    "conv_1": None,  # TODO: 32 × (9×3 + 1)
    "conv_2": None,  # TODO: 64 × (9×32 + 1)
    "conv_3": None,  # TODO: 128 × (9×64 + 1)
    "conv_4": None,  # TODO: 128 × (9×128 + 1)
}
print("\nExpected parameter counts:", expected)

# ─────────────────────────────────────────────
# STEP 4: Compile and train
# ─────────────────────────────────────────────

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

history = model.fit(
    X_train, y_train,
    epochs=10,
    validation_data=(X_val, y_val),
    batch_size=32,
    verbose=1
)

final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
print(f"\nFinal train_accuracy: {final_train_acc:.4f}")
print(f"Final val_accuracy:   {final_val_acc:.4f}")

# ─────────────────────────────────────────────
# STEP 5: Single-image inference
# ─────────────────────────────────────────────

def predict_single(model, image_float32):
    """image_float32: shape (64, 64, 3), values in [0,1]"""
    # TODO: add batch dimension, call model.predict(), return probability
    batch = np.expand_dims(image_float32, axis=0)  # (1, 64, 64, 3)
    prob = model.predict(batch, verbose=0)[0][0]
    return prob

day_img = make_day_clear_image()
night_img = make_night_rainy_image()

p_day = predict_single(model, day_img)
p_night = predict_single(model, night_img)

CLASS_NAMES = {0: "day_clear", 1: "night_rainy"}
print(f"\nDay image   → P(night_rainy) = {p_day:.4f} → predicted: {CLASS_NAMES[int(p_day > 0.5)]}")
print(f"Night image → P(night_rainy) = {p_night:.4f} → predicted: {CLASS_NAMES[int(p_night > 0.5)]}")

# ─────────────────────────────────────────────
# STEP 6: Plot training curves (save to outputs/)
# ─────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['accuracy'], label='train')
axes[0].plot(history.history['val_accuracy'], label='val')
axes[0].set_title('Accuracy')
axes[0].legend()
axes[1].plot(history.history['loss'], label='train')
axes[1].plot(history.history['val_loss'], label='val')
axes[1].set_title('Loss')
axes[1].legend()
plt.tight_layout()
plt.savefig('outputs/lec05_a1_training_curves.png')
print("\nSaved: outputs/lec05_a1_training_curves.png")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# val_accuracy = X.XX (after 10 epochs)
# Prediction for day image: X.XXXX
# Prediction for night image: X.XXXX
# ─────────────────────────────────────────────
