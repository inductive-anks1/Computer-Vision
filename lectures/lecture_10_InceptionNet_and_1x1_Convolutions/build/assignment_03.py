# Lecture 10 — Assignment 3: Pipeline — Build modules/backbone_v4.py
# Task: InceptionV3 transfer learning backbone WITH multi-scale feature pyramid exposure.
# Self-driving use case: Multi-task feature extraction (one backbone, many task heads).
# Prior: Lectures 5/8/9 (backbone interfaces), Lecture 10 (Inception, 1×1 reduction)
# Required metric: val_accuracy + pyramid feature shapes + v3-vs-v4 comparison

# ─────────────────────────────────────────────────────────────────────────────
# First: create modules/backbone_v4.py following the contract below.
# Then run this script to verify multi-scale features work.
# ─────────────────────────────────────────────────────────────────────────────

# modules/backbone_v4.py interface:
#
# from tensorflow.keras.applications import InceptionV3
# from tensorflow.keras import layers, models, Model
# import tensorflow as tf, numpy as np, cv2
#
# class InceptionDrivingBackbone:
#     CLASSES = ['day_highway', 'day_city', 'night', 'parking']
#     INPUT_SHAPE = (224, 224, 3)
#     PYRAMID_LAYERS = ['mixed3', 'mixed5', 'mixed7', 'mixed10']
#
#     def __init__(self, fine_tune_from=249):
#         self.fine_tune_from = fine_tune_from
#         self.model = None
#         self.base_model = None
#         self.feature_extractor = None
#
#     def build_model(self):
#         self.base_model = InceptionV3(weights='imagenet', include_top=False,
#                                       input_shape=self.INPUT_SHAPE)
#         self.base_model.trainable = False
#         inputs = tf.keras.Input(shape=self.INPUT_SHAPE)
#         x = layers.Rescaling(1./255)(inputs)
#         x = self.base_model(x, training=False)
#         x = layers.GlobalAveragePooling2D()(x)
#         x = layers.Dense(256, activation='relu')(x)
#         x = layers.Dropout(0.5)(x)
#         outputs = layers.Dense(len(self.CLASSES), activation='softmax')(x)
#         self.model = Model(inputs, outputs, name='InceptionV3-Driving')
#         self.model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
#                            loss='sparse_categorical_crossentropy', metrics=['accuracy'])
#         return self.model
#
#     def build_feature_extractor(self):
#         """
#         Build a Model that outputs features from each PYRAMID_LAYER.
#         This is the unique capability of backbone_v4 — multi-scale features
#         for downstream tasks (detection, segmentation).
#         """
#         outputs = [self.base_model.get_layer(name).output for name in self.PYRAMID_LAYERS]
#         self.feature_extractor = Model(self.base_model.input, outputs,
#                                        name='InceptionV3-Pyramid')
#         return self.feature_extractor
#
#     def extract_pyramid_features(self, bgr_image):
#         if self.feature_extractor is None:
#             self.build_feature_extractor()
#         rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
#         resized = cv2.resize(rgb, (224, 224)).astype(np.float32)
#         batch = np.expand_dims(resized, axis=0)
#         features = self.feature_extractor.predict(batch, verbose=0)
#         return {name: feat[0] for name, feat in zip(self.PYRAMID_LAYERS, features)}
#
#     def enable_fine_tuning(self):
#         self.base_model.trainable = True
#         for layer in self.base_model.layers[:self.fine_tune_from]:
#             layer.trainable = False
#         self.model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
#                            loss='sparse_categorical_crossentropy', metrics=['accuracy'])
#
#     def train(self, X, y, epochs_head=10, epochs_ft=10, validation_split=0.2):
#         from tensorflow.keras.callbacks import EarlyStopping
#         cb = [EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
#         h1 = self.model.fit(X, y, epochs=epochs_head, validation_split=validation_split,
#                             batch_size=16, callbacks=cb, verbose=1)
#         if epochs_ft > 0:
#             self.enable_fine_tuning()
#             h2 = self.model.fit(X, y, epochs=epochs_ft, validation_split=validation_split,
#                                 batch_size=16, callbacks=cb, verbose=1)
#             return h1, h2
#         return h1, None
#
#     def predict(self, bgr_image):
#         rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
#         resized = cv2.resize(rgb, (224, 224)).astype(np.float32)
#         batch = np.expand_dims(resized, axis=0)
#         probs = self.model.predict(batch, verbose=0)[0]
#         idx = np.argmax(probs)
#         return {'class': self.CLASSES[idx], 'confidence': float(probs[idx]),
#                 'all_probs': {c: float(p) for c, p in zip(self.CLASSES, probs)}}
#
#     def save(self, path): self.model.save(path)
#     def load(self, path):
#         self.model = tf.keras.models.load_model(path)
#         # Re-extract base for pyramid features (the loaded model may not preserve it)
#         for layer in self.model.layers:
#             if 'inception' in layer.name.lower():
#                 self.base_model = layer
#                 break

# ─────────────────────────────────────────────
# Test runner
# ─────────────────────────────────────────────

import numpy as np
import matplotlib.pyplot as plt
import os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

from modules.backbone_v4 import InceptionDrivingBackbone

# Synthetic 4-class driving dataset
def make_scene(class_idx, n=60, size=224):
    imgs = []
    for _ in range(n):
        base = np.random.randint(50+class_idx*40, 100+class_idx*40, (size,size,3), dtype=np.uint8)
        if class_idx == 0: base[size//2-4:size//2+4, :, :] = 210
        elif class_idx == 1:
            for _ in range(8):
                r, c = np.random.randint(0, size-30, 2)
                base[r:r+30, c:c+30, :] = np.random.randint(50, 255, 3, dtype=np.uint8)
        elif class_idx == 2:
            base = np.random.randint(5, 50, (size, size, 3), dtype=np.uint8)
            for _ in range(5):
                r, c = np.random.randint(20, size-20, 2)
                base[r:r+5, c:c+5, :] = np.random.randint(180, 255, (5, 5, 3), dtype=np.uint8)
        else:
            for row in range(0, size, 50): base[row:row+3, :, :] = 200
            for col in range(0, size, 50): base[:, col:col+3, :] = 200
        imgs.append(base.astype(np.float32))
    return np.stack(imgs)

CLASSES = ['day_highway', 'day_city', 'night', 'parking']
N = 60
X = np.concatenate([make_scene(i, N) for i in range(4)])
y = np.concatenate([np.full(N, i, dtype=np.int32) for i in range(4)])
idx = np.random.permutation(len(X)); X, y = X[idx], y[idx]

# ─────────────────────────────────────────────
# Build and train backbone_v4
# ─────────────────────────────────────────────

print("="*50 + "\nBuilding InceptionV3 backbone_v4\n" + "="*50)
clf = InceptionDrivingBackbone(fine_tune_from=249)
clf.build_model()
clf.model.summary()

total = clf.model.count_params()
trainable = sum(np.prod(v.shape) for v in clf.model.trainable_variables)
print(f"\nTotal params: {total:,}")
print(f"Trainable params (head): {trainable:,}")
print(f"Frozen (InceptionV3 base): {total - trainable:,}")

print("\n" + "="*50 + "\nTraining (2-stage)\n" + "="*50)
h1, h2 = clf.train(X, y, epochs_head=6, epochs_ft=6, validation_split=0.2)

stage1_val = max(h1.history['val_accuracy'])
stage2_val = max(h2.history['val_accuracy']) if h2 else stage1_val
print(f"\nStage 1 (frozen base) best val_acc: {stage1_val:.4f}")
print(f"Stage 2 (fine-tuned)  best val_acc: {stage2_val:.4f}")

clf.save('checkpoints/backbone_v4.h5')
print("Saved: checkpoints/backbone_v4.h5")

# ─────────────────────────────────────────────
# Multi-scale feature pyramid (unique to backbone_v4)
# ─────────────────────────────────────────────

print("\n" + "="*50 + "\nMulti-scale Feature Pyramid Extraction\n" + "="*50)
clf.build_feature_extractor()

# Test image (BGR uint8)
test_img_rgb = make_scene(0, n=1)[0].astype(np.uint8)
test_img_bgr = test_img_rgb[:, :, ::-1]

pyramid = clf.extract_pyramid_features(test_img_bgr)

print("\nPyramid feature shapes (progressively deeper):")
for layer_name, feat in pyramid.items():
    print(f"  {layer_name:<10}: shape {feat.shape}")

# Visualize one feature map per pyramid level
fig, axes = plt.subplots(1, len(pyramid), figsize=(16, 4))
for ax, (name, feat) in zip(axes, pyramid.items()):
    # Show channel 0 of the feature map
    ax.imshow(feat[:, :, 0], cmap='viridis')
    ax.set_title(f'{name}\n{feat.shape}', fontsize=9)
    ax.axis('off')
plt.suptitle('InceptionV3 Multi-Scale Feature Pyramid')
plt.tight_layout()
plt.savefig('outputs/v4_pyramid_features.png')
print("\nSaved: outputs/v4_pyramid_features.png")

# ─────────────────────────────────────────────
# Inference on 4 test classes
# ─────────────────────────────────────────────

print("\n--- Inference Results ---")
for i, class_name in enumerate(CLASSES):
    test_img = make_scene(i, n=1)[0].astype(np.uint8)
    test_bgr = test_img[:, :, ::-1]
    result = clf.predict(test_bgr)
    correct = "✓" if result['class'] == class_name else "✗"
    print(f"  True: {class_name:<15} → Pred: {result['class']:<15} (conf: {result['confidence']:.4f}) {correct}")

# ─────────────────────────────────────────────
# Compare with backbone_v3 (ResNet)
# ─────────────────────────────────────────────

try:
    from modules.backbone_v3 import ResNetDrivingBackbone
    v3 = ResNetDrivingBackbone(task='scene')
    v3.load('checkpoints/backbone_v3_scene.h5')
    sp = int(0.8*len(X))
    X_norm = X[sp:] / 255.0
    _, v3_acc = v3.model.evaluate(X_norm, y[sp:], verbose=0)

    print("\n" + "="*70)
    print(f"{'Backbone':<20}|{'Params':>12}|{'Val Acc':>10}|{'Pyramid?'}")
    print("-"*70)
    print(f"{'v3 (ResNet50)':<20}|{v3.model.count_params():>12,}|{v3_acc:>10.4f}|No")
    print(f"{'v4 (InceptionV3)':<20}|{total:>12,}|{stage2_val:>10.4f}|Yes (4 levels)")
    print("="*70)
except Exception as e:
    print(f"\nbackbone_v3 comparison skipped: {e}")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Stage 1 + Stage 2 val_accuracies
# Pyramid feature shape table (4 layers, decreasing spatial size)
# Inference table (all 4 classes predicted)
# v3 vs v4 comparison
# ─────────────────────────────────────────────
