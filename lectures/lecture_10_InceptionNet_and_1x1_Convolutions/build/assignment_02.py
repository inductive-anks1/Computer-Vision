# Lecture 10 — Assignment 2: Experiment — ResNet vs Inception on Lane Departure Detection
# Task: Build mini ResNet and mini Inception. Train both on synthetic lane data.
#       Test on varying lane line widths to expose multi-scale advantage of Inception.
# Prior: Lecture 6 (callbacks+aug), Lecture 9 (ResNet basic block), Lecture 10 (Inception)
# Self-driving use case: Lane departure detection — multi-scale feature requirement
# Required metric: full comparison table across 3 lane widths

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import time, os

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Synthetic lane departure dataset
# Class 0: within_lane (line near image center)
# Class 1: departing (line offset 10-25 pixels)
# ─────────────────────────────────────────────

def make_lane_image(class_idx, lane_width=3, size=64):
    """
    Generate a (size, size, 3) image with a horizontal lane line.
    class 0: line near center (offset 0-3 pixels)
    class 1: line significantly offset (offset 10-25 pixels)
    """
    img = np.random.randint(60, 100, (size, size, 3), dtype=np.uint8)  # asphalt grey
    center = size // 2
    if class_idx == 0:
        offset = np.random.randint(-3, 4)
    else:
        offset = np.random.choice([-1, 1]) * np.random.randint(10, 26)
    line_row = center + offset
    # Draw line
    half_width = lane_width // 2
    img[max(0,line_row-half_width):min(size,line_row+half_width+1), :, :] = 230
    return img.astype(np.float32) / 255.0

def make_dataset(lane_width=3, n_per_class=200, size=64):
    X = np.concatenate([
        np.stack([make_lane_image(0, lane_width, size) for _ in range(n_per_class)]),
        np.stack([make_lane_image(1, lane_width, size) for _ in range(n_per_class)]),
    ])
    y = np.array([0]*n_per_class + [1]*n_per_class, dtype=np.int32)
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]

# Training set: medium-width lanes
X_train, y_train = make_dataset(lane_width=4, n_per_class=200)
sp = int(0.8 * len(X_train))
X_tr, X_val = X_train[:sp], X_train[sp:]
y_tr, y_val = y_train[:sp], y_train[sp:]
print(f"Training dataset (lane_width=4): {X_train.shape}")

# Eval sets at different lane widths
X_thin, y_thin = make_dataset(lane_width=1, n_per_class=100)
X_med,  y_med  = make_dataset(lane_width=4, n_per_class=100)
X_thick,y_thick= make_dataset(lane_width=9, n_per_class=100)

# ─────────────────────────────────────────────
# STEP 2: Build Mini ResNet
# 4 basic blocks (similar to Lecture 9 Assignment 1)
# ─────────────────────────────────────────────

def basic_block(x, filters, stride=1):
    shortcut = x
    x = layers.Conv2D(filters, 3, strides=stride, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, 3, strides=1, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    return x

def build_mini_resnet(input_shape=(64, 64, 3), n_classes=2):
    inputs = tf.keras.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = basic_block(x, 32, stride=1)
    x = basic_block(x, 64, stride=2)
    x = basic_block(x, 64, stride=1)
    x = basic_block(x, 128, stride=2)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(n_classes, activation='softmax')(x)
    return models.Model(inputs, x, name='Mini-ResNet')

# ─────────────────────────────────────────────
# STEP 3: Build Mini Inception
# 3 Inception modules + stem (no auxiliaries for fair comparison on tiny data)
# ─────────────────────────────────────────────

def small_inception(x, f_1x1, f_3x3_r, f_3x3, f_5x5_r, f_5x5, f_pool):
    """Smaller Inception module suited to 64×64 inputs."""
    b1 = layers.Conv2D(f_1x1, 1, padding='same', activation='relu')(x)
    b2 = layers.Conv2D(f_3x3_r, 1, padding='same', activation='relu')(x)
    b2 = layers.Conv2D(f_3x3, 3, padding='same', activation='relu')(b2)
    b3 = layers.Conv2D(f_5x5_r, 1, padding='same', activation='relu')(x)
    b3 = layers.Conv2D(f_5x5, 5, padding='same', activation='relu')(b3)
    b4 = layers.MaxPooling2D(3, strides=1, padding='same')(x)
    b4 = layers.Conv2D(f_pool, 1, padding='same', activation='relu')(b4)
    return layers.concatenate([b1, b2, b3, b4], axis=-1)

def build_mini_inception(input_shape=(64, 64, 3), n_classes=2):
    # TODO: Build stem + 3 Inception modules + head
    # Stem: Conv(32, 5×5, stride=2, same) → MaxPool(3×3, s=2, same)
    # 3 small_inception calls (with progressively larger filter counts)
    # GAP → Dropout(0.4) → Dense(n_classes, softmax)
    inputs = tf.keras.Input(shape=input_shape)

    # --- YOUR CODE HERE ---
    # x = layers.Conv2D(32, 5, strides=2, padding='same', activation='relu')(inputs)
    # x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
    # x = small_inception(x, 16, 16, 32, 8, 16, 16)   # ~80 channels out
    # x = small_inception(x, 32, 32, 64, 16, 32, 32)  # ~160 channels out
    # x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
    # x = small_inception(x, 64, 64, 96, 16, 32, 32)  # ~224 channels out
    # x = layers.GlobalAveragePooling2D()(x)
    # x = layers.Dropout(0.4)(x)
    # outputs = layers.Dense(n_classes, activation='softmax')(x)
    # return models.Model(inputs, outputs, name='Mini-Inception')
    pass

# ─────────────────────────────────────────────
# STEP 4: Train both and evaluate on multi-scale test sets
# ─────────────────────────────────────────────

callbacks = [EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss'),
             ReduceLROnPlateau(factor=0.2, patience=3, min_lr=1e-6, monitor='val_loss')]

results = {}

for name, builder in [("Mini-ResNet", build_mini_resnet),
                       ("Mini-Inception", build_mini_inception)]:
    print(f"\n{'='*40}\nTraining: {name}\n{'='*40}")
    model = builder()
    if model is None:
        print(f"{name} NOT IMPLEMENTED, skipping...")
        continue

    model.compile(loss='sparse_categorical_crossentropy',
                  optimizer='adam', metrics=['accuracy'])
    n_params = model.count_params()

    t0 = time.time()
    h = model.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                  epochs=20, batch_size=32, callbacks=callbacks, verbose=0)
    elapsed = time.time() - t0

    train_acc = h.history['accuracy'][-1]
    val_acc = max(h.history['val_accuracy'])

    # Evaluate on each lane-width test set
    _, thin_acc  = model.evaluate(X_thin, y_thin, verbose=0)
    _, med_acc   = model.evaluate(X_med, y_med, verbose=0)
    _, thick_acc = model.evaluate(X_thick, y_thick, verbose=0)

    results[name] = dict(params=n_params, time_s=elapsed,
                          val_acc=val_acc, thin_acc=thin_acc,
                          med_acc=med_acc, thick_acc=thick_acc)
    print(f"  Params: {n_params:,} | Time: {elapsed:.1f}s")
    print(f"  Val: {val_acc:.4f} | Thin: {thin_acc:.4f} | Med: {med_acc:.4f} | Thick: {thick_acc:.4f}")

# ─────────────────────────────────────────────
# STEP 5: Comparison table
# ─────────────────────────────────────────────

print("\n" + "="*95)
print(f"{'Model':<16}|{'Params':>10}|{'Time':>8}|{'Val Acc':>8}|{'Thin Acc':>10}|{'Med Acc':>10}|{'Thick Acc':>10}")
print("-"*95)
for name, r in results.items():
    print(f"{name:<16}|{r['params']:>10,}|{r['time_s']:>7.1f}s|"
          f"{r['val_acc']:>8.4f}|{r['thin_acc']:>10.4f}|{r['med_acc']:>10.4f}|{r['thick_acc']:>10.4f}")
print("="*95)

# ─────────────────────────────────────────────
# STEP 6: Answer questions in comments
# ─────────────────────────────────────────────

# Q1: Which model has fewer parameters?
# A1: TODO

# Q2: Does Inception's multi-scale design help on thin vs thick lane test sets?
#     (Compare thin_acc and thick_acc between models)
# A2: TODO

# Q3: For a real-time lane departure system, would you choose ResNet or Inception
#     based on this experiment? Justify in one sentence.
# A3: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Full comparison table
# Answer to Q3 (architecture choice + justification)
# ─────────────────────────────────────────────
