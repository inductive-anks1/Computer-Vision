# Lecture 05 — Assignment 3: Pipeline — Build backbone_v1.py
# Task: Create modules/backbone_v1.py — first trained CNN backbone for the self-driving pipeline.
# 4 scene classes: day_highway / day_city / night / parking
# This file is a RUNNER that trains backbone_v1 and verifies it works end-to-end.
# The actual class goes into modules/backbone_v1.py.
# Required metric: val_accuracy >= 0.60 after 20 epochs, predict() output for all 4 classes.

import numpy as np
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

os.makedirs("outputs", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# You must first create:  modules/backbone_v1.py
# Below is the interface contract. Implement it in that file.
# ─────────────────────────────────────────────────────────────────────────────

# modules/backbone_v1.py should look like this:
#
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras import layers, models
# import matplotlib.pyplot as plt
# import cv2
#
# class DrivingSceneClassifier:
#     CLASSES = ['day_highway', 'day_city', 'night', 'parking']
#     INPUT_SHAPE = (64, 64, 3)
#
#     def __init__(self):
#         self.model = None
#
#     def build_model(self):
#         """4-block CNN, Softmax output for 4 classes. Returns self.model."""
#         self.model = models.Sequential([
#             layers.Conv2D(32, (3,3), activation='relu', input_shape=self.INPUT_SHAPE),
#             layers.MaxPooling2D(2, 2),
#             layers.Conv2D(64, (3,3), activation='relu'),
#             layers.MaxPooling2D(2, 2),
#             layers.Conv2D(128, (3,3), activation='relu'),
#             layers.MaxPooling2D(2, 2),
#             layers.Conv2D(128, (3,3), activation='relu'),
#             layers.MaxPooling2D(2, 2),
#             layers.GlobalAveragePooling2D(),  # use GAP, not Flatten
#             layers.Dense(64, activation='relu'),
#             layers.Dense(len(self.CLASSES), activation='softmax'),
#         ])
#         self.model.compile(loss='sparse_categorical_crossentropy',
#                            optimizer='adam', metrics=['accuracy'])
#         return self.model
#
#     def train(self, X_train, y_train, epochs=20, validation_split=0.2):
#         """Train and return history."""
#         if self.model is None:
#             self.build_model()
#         history = self.model.fit(X_train, y_train, epochs=epochs,
#                                  validation_split=validation_split,
#                                  batch_size=32, verbose=1)
#         return history
#
#     def predict(self, bgr_image):
#         """
#         Single image inference.
#         Input: BGR numpy array (any size, uint8)
#         Output: {'class': 'day_highway', 'confidence': 0.87, 'all_probs': [...]}
#         """
#         # 1. Convert BGR to RGB
#         # 2. Resize to INPUT_SHAPE[:2]
#         # 3. Normalize /255.0
#         # 4. Add batch dimension
#         # 5. model.predict(), argmax, build dict
#         import cv2
#         rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
#         resized = cv2.resize(rgb, self.INPUT_SHAPE[:2])
#         normalized = resized.astype(np.float32) / 255.0
#         batch = np.expand_dims(normalized, axis=0)
#         probs = self.model.predict(batch, verbose=0)[0]
#         class_idx = np.argmax(probs)
#         return {
#             'class': self.CLASSES[class_idx],
#             'confidence': float(probs[class_idx]),
#             'all_probs': {c: float(p) for c, p in zip(self.CLASSES, probs)}
#         }
#
#     def save(self, path):
#         self.model.save(path)
#
#     def load(self, path):
#         self.model = tf.keras.models.load_model(path)


# ─────────────────────────────────────────────
# STEP 1: Generate synthetic 4-class driving dataset
# ─────────────────────────────────────────────

def make_day_highway():
    """Bright (mean ~160), horizontal grey stripes (road lanes)."""
    img = np.random.randint(120, 180, (64, 64, 3), dtype=np.uint8)
    for row in [20, 40]:
        img[row:row+3, :, :] = np.random.randint(200, 240, (3, 64, 3), dtype=np.uint8)
    return img

def make_day_city():
    """Bright (mean ~140), random coloured blobs (cars, buildings)."""
    img = np.random.randint(100, 180, (64, 64, 3), dtype=np.uint8)
    for _ in range(5):
        r, c = np.random.randint(0, 50, 2)
        h, w = np.random.randint(5, 15, 2)
        colour = np.random.randint(50, 255, 3, dtype=np.uint8)
        img[r:r+h, c:c+w, :] = colour
    return img

def make_night():
    """Dark (mean ~30), small bright spots (headlights)."""
    img = np.random.randint(5, 50, (64, 64, 3), dtype=np.uint8)
    for _ in range(4):
        r, c = np.random.randint(10, 55, 2)
        img[r:r+3, c:c+3, :] = np.random.randint(180, 255, (3, 3, 3), dtype=np.uint8)
    return img

def make_parking():
    """Medium brightness, grid-like lines."""
    img = np.full((64, 64, 3), 100, dtype=np.uint8) + np.random.randint(-20, 20, (64, 64, 3), dtype=np.int16).astype(np.uint8)
    for row in range(0, 64, 16):
        img[row:row+2, :, :] = 200
    for col in range(0, 64, 16):
        img[:, col:col+2, :] = 200
    return img

N = 100
makers = [make_day_highway, make_day_city, make_night, make_parking]
X_list, y_list = [], []
for label, maker in enumerate(makers):
    images = np.stack([maker().astype(np.float32) / 255.0 for _ in range(N)])
    X_list.append(images)
    y_list.append(np.full(N, label, dtype=np.int32))

X = np.concatenate(X_list)
y = np.concatenate(y_list)
idx = np.random.permutation(len(X))
X, y = X[idx], y[idx]
print(f"Dataset: {X.shape}, labels unique: {np.unique(y)}")

# ─────────────────────────────────────────────
# STEP 2: Import and train DrivingSceneClassifier
# ─────────────────────────────────────────────

from modules.backbone_v1 import DrivingSceneClassifier

clf = DrivingSceneClassifier()
clf.build_model()
clf.model.summary()

history = clf.train(X, y, epochs=20, validation_split=0.2)

final_val_acc = history.history['val_accuracy'][-1]
print(f"\nFinal val_accuracy: {final_val_acc:.4f}")
assert final_val_acc >= 0.60, f"val_accuracy {final_val_acc:.4f} < 0.60 — keep training or fix your architecture"

# ─────────────────────────────────────────────
# STEP 3: Save the model
# ─────────────────────────────────────────────

clf.save('checkpoints/backbone_v1.h5')
print("Saved to checkpoints/backbone_v1.h5")

# ─────────────────────────────────────────────
# STEP 4: Run predict() on one image of each class
# ─────────────────────────────────────────────

import cv2
test_images = {
    'day_highway': make_day_highway(),
    'day_city':    make_day_city(),
    'night':       make_night(),
    'parking':     make_parking(),
}

print("\n--- Inference Results ---")
for true_class, img_uint8 in test_images.items():
    result = clf.predict(img_uint8)
    print(f"True: {true_class:15s} → Predicted: {result['class']:15s} (confidence: {result['confidence']:.4f})")

# ─────────────────────────────────────────────
# STEP 5: Plot and save training curves
# ─────────────────────────────────────────────

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['accuracy'], label='train')
axes[0].plot(history.history['val_accuracy'], label='val')
axes[0].set_title('backbone_v1 Accuracy')
axes[0].legend()
axes[1].plot(history.history['loss'], label='train')
axes[1].plot(history.history['val_loss'], label='val')
axes[1].set_title('backbone_v1 Loss')
axes[1].legend()
plt.tight_layout()
plt.savefig('outputs/backbone_v1_curves.png')
print("\nSaved: outputs/backbone_v1_curves.png")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# val_accuracy = X.XX after 20 epochs
# Inference table (true class → predicted class + confidence for all 4)
# ─────────────────────────────────────────────
