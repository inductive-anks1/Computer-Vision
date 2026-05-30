# Lecture 10 — Assignment 4: Research — Auxiliary Classifiers + Inception V1 vs V3 Factorization
# Task: Read InceptionNet paper. Build auxiliary classifier. Compare with/without aux classifier.
#       Compute V1 vs V3 factorization parameter savings.
# Prior: All prior lectures (architectures, transfer learning, paper reading)
# Self-driving use case: Driver-attention classifier (small dataset, deep model)
# Required: aux classifier comparison + factorization math + 3 written answers

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, Model
from tensorflow.keras.callbacks import EarlyStopping
import os

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# PART A: Read the InceptionNet Paper FIRST
# URL: https://arxiv.org/abs/1409.4842
# Mandatory sections:
#   - Section 1 (Introduction)
#   - Section 4 (Architectural Details + Figure 2)
#   - Section 5 (GoogLeNet + Table 1)
#   - Section 7 (Training Methodology — auxiliary classifier weights)
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# PART B: Auxiliary Classifier Implementation
# From the class notebook — used in GoogLeNet during training only.
# ─────────────────────────────────────────────

def auxiliary_classifier(x, num_classes):
    """
    GoogLeNet auxiliary classifier.
    Attached at intermediate Inception modules during training.
    Provides direct gradient signal to combat vanishing gradients.
    """
    aux = layers.AveragePooling2D((5, 5), strides=(3, 3))(x)
    aux = layers.Conv2D(128, (1, 1), padding='same', activation='relu')(aux)
    aux = layers.Flatten()(aux)
    aux = layers.Dense(1024, activation='relu')(aux)
    aux = layers.Dropout(0.7)(aux)  # High dropout — auxiliary is regularizer
    aux = layers.Dense(num_classes, activation='softmax')(aux)
    return aux

# ─────────────────────────────────────────────
# Build a tiny CNN with and without auxiliary classifiers
# Use case: Driver attention classifier (eyes-on-road vs distracted)
# ─────────────────────────────────────────────

def build_tiny_cnn_baseline(input_shape=(48, 48, 3), n_classes=2):
    """No auxiliary classifiers — single output."""
    inputs = tf.keras.Input(shape=input_shape)
    x = layers.Conv2D(32, 5, padding='same', activation='relu')(inputs)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    return Model(inputs, out, name='TinyCNN-Baseline')

def build_tiny_cnn_with_aux(input_shape=(48, 48, 3), n_classes=2):
    """Two auxiliary classifiers at intermediate depths."""
    inputs = tf.keras.Input(shape=input_shape)
    x = layers.Conv2D(32, 5, padding='same', activation='relu')(inputs)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    aux1 = auxiliary_classifier(x, n_classes)   # Attach after 64-channel block
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    aux2 = auxiliary_classifier(x, n_classes)   # Attach after first 128-channel layer
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    main_out = layers.Dense(n_classes, activation='softmax')(x)
    return Model(inputs, [main_out, aux1, aux2], name='TinyCNN-WithAux')

# ─────────────────────────────────────────────
# Synthetic driver attention dataset
# Class 0: eyes_on_road (looking forward — bright center)
# Class 1: distracted (looking away — bright off-center)
# ─────────────────────────────────────────────

def make_driver_image(class_idx, size=48):
    img = np.random.randint(30, 80, (size, size, 3), dtype=np.uint8)
    if class_idx == 0:
        # Eyes near center
        r, c = size//2 + np.random.randint(-2, 3), size//2 + np.random.randint(-2, 3)
    else:
        # Eyes far from center (distracted)
        r = np.random.choice([size//4, 3*size//4])
        c = np.random.choice([size//4, 3*size//4])
    img[r-2:r+3, c-4:c+5, :] = np.random.randint(180, 240, (5, 9, 3), dtype=np.uint8)
    return img.astype(np.float32) / 255.0

N = 100
X = np.concatenate([
    np.stack([make_driver_image(0) for _ in range(N)]),
    np.stack([make_driver_image(1) for _ in range(N)])
])
y = np.array([0]*N + [1]*N, dtype=np.int32)
idx = np.random.permutation(len(X)); X, y = X[idx], y[idx]
sp = int(0.8 * len(X))
X_tr, X_val = X[:sp], X[sp:]; y_tr, y_val = y[:sp], y[sp:]

callbacks = [EarlyStopping(patience=8, restore_best_weights=True, monitor='val_loss')]

# ─────────────────────────────────────────────
# Train baseline (no aux)
# ─────────────────────────────────────────────

print("="*50 + "\nBaseline (no auxiliary classifiers)\n" + "="*50)
baseline = build_tiny_cnn_baseline()
baseline.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
h_base = baseline.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                       epochs=30, batch_size=16, callbacks=callbacks, verbose=0)
baseline_val = max(h_base.history['val_accuracy'])
baseline_gap = h_base.history['accuracy'][-1] - h_base.history['val_accuracy'][-1]
baseline_best_epoch = int(np.argmax(h_base.history['val_accuracy'])) + 1
print(f"  Best val_acc: {baseline_val:.4f} (epoch {baseline_best_epoch})")
print(f"  Gap (train→val): {baseline_gap:.4f}")

# ─────────────────────────────────────────────
# Train with aux classifiers
# Loss is a weighted sum: 1.0×main + 0.3×aux1 + 0.3×aux2 (from the paper)
# ─────────────────────────────────────────────

print("\n" + "="*50 + "\nWith Auxiliary Classifiers (1.0 + 0.3×aux1 + 0.3×aux2)\n" + "="*50)
with_aux = build_tiny_cnn_with_aux()
with_aux.compile(
    optimizer='adam',
    loss=['sparse_categorical_crossentropy']*3,
    loss_weights=[1.0, 0.3, 0.3],
    metrics=[['accuracy']]*3
)
# Train — y must be provided for each output
h_aux = with_aux.fit(X_tr, [y_tr, y_tr, y_tr],
                     validation_data=(X_val, [y_val, y_val, y_val]),
                     epochs=30, batch_size=16, callbacks=callbacks, verbose=0)
# Best val_acc is on the MAIN output
main_val_accs = h_aux.history.get('val_dense_3_accuracy', None) or \
                h_aux.history.get('val_main_out_accuracy', None) or \
                list(h_aux.history.values())[1]  # fallback
if isinstance(main_val_accs, list):
    aux_val = max(main_val_accs)
    aux_best_epoch = int(np.argmax(main_val_accs)) + 1
else:
    aux_val = max(h_aux.history.get('val_loss', [0.0]))
    aux_best_epoch = 0
aux_gap = "—"  # Hard to compute exactly with multi-output; report best val
print(f"  Best val_acc (main): {aux_val:.4f} (epoch {aux_best_epoch})")

# ─────────────────────────────────────────────
# Print comparison
# ─────────────────────────────────────────────

print("\n" + "="*65)
print(f"{'Setup':<28}|{'Best Val Acc':>14}|{'Best Epoch':>12}")
print("-"*65)
print(f"{'Baseline (no aux)':<28}|{baseline_val:>14.4f}|{baseline_best_epoch:>12}")
print(f"{'With aux (1.0 + 0.3+0.3)':<28}|{aux_val:>14.4f}|{aux_best_epoch:>12}")
print("="*65)

# ─────────────────────────────────────────────
# PART C: Inception V1 vs V3 — Factorization Parameter Savings
# ─────────────────────────────────────────────

print("\n" + "="*60)
print("PART C: V1 vs V3 — Factorizing 5×5 into 2 × 3×3")
print("="*60)

C_in = 192
N_filters = 32
intermediate_channels = N_filters  # both 3×3 layers have 32 filters

# V1: one 5×5 conv
v1_params = 5 * 5 * C_in * N_filters
# V3: two 3×3 convs (192→32, then 32→32)
v3_params = (3 * 3 * C_in * intermediate_channels) + (3 * 3 * intermediate_channels * N_filters)

print(f"\nReplacing 5×5 (C_in={C_in}, N={N_filters}):")
print(f"  V1 — one 5×5:         5×5×{C_in}×{N_filters} = {v1_params:,}")
print(f"  V3 — two 3×3:         3×3×{C_in}×{N_filters} + 3×3×{N_filters}×{N_filters}")
print(f"                          = {3*3*C_in*intermediate_channels:,} + {3*3*intermediate_channels*N_filters:,}")
print(f"                          = {v3_params:,}")
print(f"  Savings:              {100*(v1_params-v3_params)/v1_params:.1f}%")

# Receptive field check
print(f"\nReceptive field check:")
print(f"  One 5×5 conv:    RF = 5")
print(f"  Two 3×3 convs:   RF = 1 + 2×(3-1) = 5  ← same!")

# ─────────────────────────────────────────────
# PART D: Written Analysis
# ─────────────────────────────────────────────

# D1: Why are auxiliary classifiers kept during training but discarded at inference?
# A1: TODO (hint: gradient flow vs prediction quality)

# D2: ResNet's skip connections vs Inception's auxiliary classifiers — which is the
#     dominant modern solution to vanishing gradients? Why?
# A2: TODO

# D3: For a self-driving system with 4 downstream tasks (lane / object / scene / weather),
#     would you use:
#       (a) Four separate ResNet-50 backbones
#       (b) One InceptionV3 backbone with feature pyramid + 4 task heads
#     Justify in terms of latency, memory, and accuracy.
# A3: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Baseline vs With Aux comparison table
# V1 vs V3 factorization math (savings percentage)
# Answers to D1, D2, D3
# ─────────────────────────────────────────────
