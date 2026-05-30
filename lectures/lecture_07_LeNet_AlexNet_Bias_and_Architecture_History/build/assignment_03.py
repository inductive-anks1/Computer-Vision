# Lecture 07 — Assignment 3: Pipeline — Build modules/lenet_classifier.py
# Task: LeNet-based speed limit digit classifier for the self-driving pipeline.
# Use case: Object detector crops a speed limit sign → lenet_classifier reads the digit.
# Prior concepts: Lecture 5 (backbone_v1 interface pattern), Lecture 6 (augmentation+callbacks)
# Required metric: ~61K params, val_accuracy, 4 inference results, checkpoint saved

# ─────────────────────────────────────────────────────────────────────────────
# First: create modules/lenet_classifier.py with the class below.
# Then run this script to verify it works end-to-end.
# ─────────────────────────────────────────────────────────────────────────────

# modules/lenet_classifier.py interface contract:
#
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras import layers, models
# import cv2
#
# class SignDigitClassifier:
#     CLASSES = [30, 50, 60, 80]   # speed limits in km/h
#     INPUT_SHAPE = (32, 32, 1)    # grayscale 32×32
#
#     def __init__(self):
#         self.model = None
#
#     def build_model(self):
#         """Exact LeNet-5 architecture, 4-class output."""
#         self.model = models.Sequential([
#             layers.Conv2D(6, (5,5), activation='tanh', input_shape=self.INPUT_SHAPE, padding='valid'),
#             layers.AveragePooling2D(pool_size=(2,2), strides=2),
#             layers.Conv2D(16, (5,5), activation='tanh', padding='valid'),
#             layers.AveragePooling2D(pool_size=(2,2), strides=2),
#             layers.Conv2D(120, (5,5), activation='tanh', padding='valid'),
#             layers.Flatten(),
#             layers.Dense(84, activation='tanh'),
#             layers.Dense(len(self.CLASSES), activation='softmax'),
#         ])
#         self.model.compile(loss='sparse_categorical_crossentropy',
#                            optimizer='adam', metrics=['accuracy'])
#         return self.model
#
#     def preprocess(self, bgr_image):
#         """
#         Convert a BGR dashcam crop of a speed limit sign to model input.
#         Steps:
#           1. cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
#           2. cv2.resize(gray, (32, 32))
#           3. normalize /255.0
#           4. np.expand_dims twice → (1, 32, 32, 1)
#         Returns float32 array shape (1, 32, 32, 1)
#         """
#         gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
#         resized = cv2.resize(gray, (32, 32))
#         normalized = resized.astype(np.float32) / 255.0
#         return normalized[np.newaxis, :, :, np.newaxis]  # (1, 32, 32, 1)
#
#     def train(self, X_train, y_train, epochs=30, validation_split=0.2):
#         """
#         X_train: float32 array, shape (N, 32, 32, 1), values in [0,1]
#         y_train: int32 array of class indices (0–3)
#         Returns: history object
#         """
#         from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
#         if self.model is None:
#             self.build_model()
#         callbacks = [
#             EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
#             ModelCheckpoint('checkpoints/lenet_sign_best.keras',
#                             save_best_only=True, monitor='val_loss', verbose=0),
#         ]
#         return self.model.fit(X_train, y_train, epochs=epochs,
#                               validation_split=validation_split,
#                               batch_size=32, callbacks=callbacks, verbose=1)
#
#     def predict(self, bgr_patch):
#         """
#         Single sign crop inference.
#         Input: BGR uint8 image of any size
#         Output: {'speed_limit': 60, 'confidence': 0.91, 'all_probs': {30: 0.02, 50: 0.03, 60: 0.91, 80: 0.04}}
#         """
#         batch = self.preprocess(bgr_patch)
#         probs = self.model.predict(batch, verbose=0)[0]
#         class_idx = np.argmax(probs)
#         return {
#             'speed_limit': self.CLASSES[class_idx],
#             'confidence': float(probs[class_idx]),
#             'all_probs': {self.CLASSES[i]: float(p) for i, p in enumerate(probs)}
#         }
#
#     def save(self, path):
#         self.model.save(path)
#
#     def load(self, path):
#         self.model = tf.keras.models.load_model(path)

# ─────────────────────────────────────────────
# Test runner
# ─────────────────────────────────────────────

import numpy as np
import matplotlib.pyplot as plt
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

from modules.lenet_classifier import SignDigitClassifier

# ─────────────────────────────────────────────
# Synthetic speed limit digit training data
# (same as Assignment 1 makers, float32 grayscale)
# ─────────────────────────────────────────────

def make_sign_30():
    img = np.zeros((32, 32), dtype=np.uint8)
    img[8:24, 14:22] = np.random.randint(180, 255, (16, 8), dtype=np.uint8)
    img[14:18, 8:14] = np.random.randint(150, 220, (4, 6), dtype=np.uint8)
    return img + np.random.randint(0, 30, (32, 32), dtype=np.uint8)

def make_sign_50():
    img = np.zeros((32, 32), dtype=np.uint8)
    img[6:10, 8:24] = np.random.randint(180, 255, (4, 16), dtype=np.uint8)
    img[6:18, 8:12] = np.random.randint(180, 255, (12, 4), dtype=np.uint8)
    img[15:20, 8:24] = np.random.randint(180, 255, (5, 16), dtype=np.uint8)
    return img + np.random.randint(0, 30, (32, 32), dtype=np.uint8)

def make_sign_60():
    img = np.zeros((32, 32), dtype=np.uint8)
    for r in range(32):
        for c in range(32):
            if (r-18)**2 + (c-16)**2 < 64:
                img[r, c] = np.random.randint(180, 255)
    return img + np.random.randint(0, 30, (32, 32), dtype=np.uint8)

def make_sign_80():
    img = np.zeros((32, 32), dtype=np.uint8)
    for r in range(32):
        for c in range(32):
            if (r-10)**2 + (c-16)**2 < 36 or (r-22)**2 + (c-16)**2 < 36:
                img[r, c] = np.random.randint(180, 255)
    return img + np.random.randint(0, 30, (32, 32), dtype=np.uint8)

sign_makers = [make_sign_30, make_sign_50, make_sign_60, make_sign_80]
N = 200
X_list, y_list = [], []
for label, maker in enumerate(sign_makers):
    imgs = np.stack([maker() for _ in range(N)])
    imgs = (imgs.astype(np.float32) / 255.0)[..., np.newaxis]  # (N, 32, 32, 1)
    X_list.append(imgs); y_list.append(np.full(N, label, dtype=np.int32))

X = np.concatenate(X_list); y = np.concatenate(y_list)
idx = np.random.permutation(len(X)); X, y = X[idx], y[idx]

# ─────────────────────────────────────────────
# Train SignDigitClassifier
# ─────────────────────────────────────────────

clf = SignDigitClassifier()
clf.build_model()
clf.model.summary()

# Verify parameter count (~61K expected)
n_params = clf.model.count_params()
print(f"\nTotal parameters: {n_params:,} (target: ~61,706)")
assert n_params < 70000, f"Too many params: {n_params}. Check architecture."

history = clf.train(X, y, epochs=30, validation_split=0.2)
best_val_acc = max(history.history['val_accuracy'])
print(f"\nBest val_accuracy: {best_val_acc:.4f}")

clf.save('checkpoints/lenet_sign_classifier.h5')
print("Saved: checkpoints/lenet_sign_classifier.h5")

# ─────────────────────────────────────────────
# Inference on 4 synthetic sign crops
# (simulate BGR crops as an object detector would provide)
# ─────────────────────────────────────────────

SPEED_LIMITS = [30, 50, 60, 80]
print("\n--- Inference on Synthetic Sign Crops ---")
for label, maker in enumerate(sign_makers):
    # Create a BGR crop (repeat grayscale to 3 channels)
    gray_patch = maker().clip(0, 255).astype(np.uint8)
    bgr_patch = np.stack([gray_patch, gray_patch, gray_patch], axis=-1)  # fake BGR

    result = clf.predict(bgr_patch)
    correct = "✓" if result['speed_limit'] == SPEED_LIMITS[label] else "✗"
    print(f"  True: {SPEED_LIMITS[label]:3d} km/h → Predicted: {result['speed_limit']:3d} km/h "
          f"(confidence: {result['confidence']:.4f}) {correct}")
    print(f"    all_probs: {result['all_probs']}")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Parameter count (must be ~61K)
# val_accuracy = X.XX
# 4 inference results with confidence values
# Checkpoint path: checkpoints/lenet_sign_classifier.h5
# ─────────────────────────────────────────────
