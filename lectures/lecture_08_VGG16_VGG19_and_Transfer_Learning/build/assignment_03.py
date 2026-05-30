# Lecture 08 — Assignment 3: Pipeline — Build modules/backbone_v2.py
# Task: VGG16 transfer learning backbone with two-stage training for self-driving pipeline.
# Prior concepts: Lectures 5+6 (backbone_v1 interface, augmentation), Lecture 7 (lenet interface)
# Required metric: Stage1 val_acc, Stage2 val_acc, 4 inference results, backbone_v1 vs v2 comparison

# ─────────────────────────────────────────────────────────────────────────────
# First: create modules/backbone_v2.py
# Then run this script to verify end-to-end.
# ─────────────────────────────────────────────────────────────────────────────

# modules/backbone_v2.py contract:
#
# from tensorflow.keras.applications import VGG16
# from tensorflow.keras import layers, models
# import tensorflow as tf, numpy as np, cv2
#
# class VGGDrivingClassifier:
#     CLASSES = ['day_highway', 'day_city', 'night', 'parking']
#     INPUT_SHAPE = (224, 224, 3)
#     BLOCK_STARTS = {1:0, 2:4, 3:7, 4:11, 5:15}   # VGG16 block → first layer index
#
#     def __init__(self, fine_tune_from_block=5):
#         self.fine_tune_from_block = fine_tune_from_block
#         self.model = None
#         self.base_model = None
#
#     def build_model(self):
#         self.base_model = VGG16(weights='imagenet', include_top=False,
#                                 input_shape=self.INPUT_SHAPE)
#         self.base_model.trainable = False
#         self.model = models.Sequential([
#             self.base_model,
#             layers.GlobalAveragePooling2D(),
#             layers.Dense(256, activation='relu'),
#             layers.Dropout(0.5),
#             layers.Dense(len(self.CLASSES), activation='softmax'),
#         ])
#         self.model.compile(
#             optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
#             loss='sparse_categorical_crossentropy', metrics=['accuracy']
#         )
#         return self.model
#
#     def enable_fine_tuning(self):
#         """Unfreeze layers from fine_tune_from_block onwards. Must recompile after."""
#         if self.fine_tune_from_block is None:
#             return
#         freeze_until = self.BLOCK_STARTS.get(self.fine_tune_from_block, 15)
#         self.base_model.trainable = True
#         for layer in self.base_model.layers[:freeze_until]:
#             layer.trainable = False
#         # recompile with lower LR
#         self.model.compile(
#             optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
#             loss='sparse_categorical_crossentropy', metrics=['accuracy']
#         )
#
#     def train(self, X_train, y_train, epochs_head=10, epochs_finetune=10, validation_split=0.2):
#         """Two-stage training. Returns (history_head, history_finetune_or_None)."""
#         from tensorflow.keras.callbacks import EarlyStopping
#         callbacks = [EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
#         h1 = self.model.fit(X_train, y_train, epochs=epochs_head,
#                             validation_split=validation_split,
#                             batch_size=16, callbacks=callbacks, verbose=1)
#         if self.fine_tune_from_block is None:
#             return h1, None
#         self.enable_fine_tuning()
#         h2 = self.model.fit(X_train, y_train, epochs=epochs_finetune,
#                             validation_split=validation_split,
#                             batch_size=16, callbacks=callbacks, verbose=1)
#         return h1, h2
#
#     def predict(self, bgr_image):
#         """BGR uint8 → {'class': str, 'confidence': float, 'all_probs': dict}"""
#         rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
#         resized = cv2.resize(rgb, (224, 224))
#         normalized = resized.astype(np.float32) / 255.0
#         batch = np.expand_dims(normalized, axis=0)
#         probs = self.model.predict(batch, verbose=0)[0]
#         class_idx = np.argmax(probs)
#         return {'class': self.CLASSES[class_idx],
#                 'confidence': float(probs[class_idx]),
#                 'all_probs': {c: float(p) for c, p in zip(self.CLASSES, probs)}}
#
#     def save(self, path): self.model.save(path)
#     def load(self, path): self.model = tf.keras.models.load_model(path)

# ─────────────────────────────────────────────
# Test runner
# ─────────────────────────────────────────────

import numpy as np
import os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

from modules.backbone_v2 import VGGDrivingClassifier

# ─────────────────────────────────────────────
# Synthetic 4-class dataset at 224×224
# ─────────────────────────────────────────────

def make_scene(class_idx, n=80, size=224):
    imgs = []
    for _ in range(n):
        base = np.random.randint(50+class_idx*40, 100+class_idx*40, (size,size,3), dtype=np.uint8)
        if class_idx == 0:
            base[size//2-4:size//2+4, :, :] = 210
        elif class_idx == 1:
            for _ in range(10):
                r, c = np.random.randint(0, size-20, 2)
                base[r:r+20, c:c+20, :] = np.random.randint(50,255,3,dtype=np.uint8)
        elif class_idx == 2:
            base = np.random.randint(5, 50, (size,size,3), dtype=np.uint8)
            for _ in range(6):
                r,c = np.random.randint(20,size-20,2)
                base[r:r+8,c:c+8,:] = np.random.randint(180,255,(8,8,3),dtype=np.uint8)
        else:
            for row in range(0,size,40): base[row:row+3,:,:]=200
            for col in range(0,size,40): base[:,col:col+3,:]=200
        imgs.append(base.astype(np.float32)/255.0)
    return np.stack(imgs)

N = 80
X = np.concatenate([make_scene(i, N) for i in range(4)])
y = np.concatenate([np.full(N, i, dtype=np.int32) for i in range(4)])
idx = np.random.permutation(len(X)); X, y = X[idx], y[idx]

# ─────────────────────────────────────────────
# Build, summarize, and train VGGDrivingClassifier
# ─────────────────────────────────────────────

clf = VGGDrivingClassifier(fine_tune_from_block=5)
clf.build_model()
clf.model.summary()

# Print trainable vs non-trainable params
total = clf.model.count_params()
trainable = sum(np.prod(v.shape) for v in clf.model.trainable_variables)
non_trainable = total - trainable
print(f"\nTotal params:        {total:>12,}")
print(f"Trainable (head):    {trainable:>12,}")
print(f"Non-trainable (VGG): {non_trainable:>12,}")

# Two-stage training
print("\n--- Stage 1: Training head only ---")
h1, h2 = clf.train(X, y, epochs_head=10, epochs_finetune=10, validation_split=0.2)

stage1_val = max(h1.history['val_accuracy'])
stage2_val = max(h2.history['val_accuracy']) if h2 else stage1_val
print(f"\nStage 1 best val_accuracy: {stage1_val:.4f}")
print(f"Stage 2 best val_accuracy: {stage2_val:.4f}")
print(f"Fine-tuning improvement:   {stage2_val - stage1_val:+.4f}")

clf.save('checkpoints/backbone_v2.h5')
print("Saved: checkpoints/backbone_v2.h5")

# ─────────────────────────────────────────────
# Inference on 4 synthetic driving scenes
# ─────────────────────────────────────────────

CLASSES = ['day_highway', 'day_city', 'night', 'parking']
print("\n--- Inference Results ---")
for i, class_name in enumerate(CLASSES):
    test_img_uint8 = make_scene(i, 1)[0]
    test_img_bgr = (test_img_uint8 * 255).astype(np.uint8)[:, :, ::-1]
    result = clf.predict(test_img_bgr)
    correct = "✓" if result['class'] == class_name else "✗"
    print(f"  True: {class_name:<15} → Predicted: {result['class']:<15} "
          f"(confidence: {result['confidence']:.4f}) {correct}")

# ─────────────────────────────────────────────
# Compare with backbone_v1 (Lecture 5)
# ─────────────────────────────────────────────

try:
    from backbone_v1 import DrivingSceneClassifier
    v1 = DrivingSceneClassifier()
    v1.load('checkpoints/backbone_v1.h5')
    v1_params = v1.model.count_params()
    # Quick val evaluation on small 64×64 subset
    X_small = np.concatenate([make_scene(i, N, size=64) for i in range(4)])
    y_small = np.concatenate([np.full(N, i, dtype=np.int32) for i in range(4)])
    _, v1_acc = v1.model.evaluate(X_small[int(0.8*len(X_small)):],
                                   y_small[int(0.8*len(y_small)):], verbose=0)
    print(f"\n--- backbone_v1 vs backbone_v2 ---")
    print(f"backbone_v1: params={v1_params:,} val_acc={v1_acc:.4f}")
    print(f"backbone_v2: params={clf.model.count_params():,} val_acc={stage2_val:.4f}")
    print(f"Improvement: {stage2_val - v1_acc:+.4f}")
except Exception as e:
    print(f"\nCould not compare with backbone_v1: {e}")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Stage 1 val_accuracy + Stage 2 val_accuracy + improvement
# 4 inference results
# backbone_v1 vs backbone_v2 comparison
# ─────────────────────────────────────────────
