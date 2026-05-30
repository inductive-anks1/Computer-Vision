# Lecture 12 — Assignment 3: Pipeline — Build modules/segmentor.py
# Task: U-Net-based DrivingSegmentor for the pipeline. Multi-class semantic scene parsing.
# Self-driving use case: 4-class scene parsing (background / road / vehicle / pedestrian)
# Prior: Lectures 5+8+9 (backbones), Lecture 11 (Conv2DTranspose), Lecture 12 (U-Net)
# Required metric: per-class IoU + mIoU + overlay PNG + multi-resolution support

# ─────────────────────────────────────────────────────────────────────────────
# First: create modules/segmentor.py following the interface below.
# Then run this script to verify end-to-end.
# ─────────────────────────────────────────────────────────────────────────────

# modules/segmentor.py interface:
#
# import numpy as np
# import cv2
# import tensorflow as tf
# from tensorflow.keras import layers, Model
#
# def conv_block(x, filters):
#     x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
#     x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
#     return x
#
# class DrivingSegmentor:
#     CLASSES = ['background', 'road', 'vehicle', 'pedestrian']
#     PALETTE = np.array([
#         [50, 50, 50],     # background → dark grey (BGR)
#         [128, 64, 128],   # road → purple (Cityscapes convention)
#         [0, 0, 255],      # vehicle → blue
#         [255, 255, 0],    # pedestrian → yellow
#     ], dtype=np.uint8)
#     INPUT_SHAPE = (128, 128, 3)
#
#     def __init__(self):
#         self.model = None
#
#     def build_model(self):
#         """Smaller U-Net for 128×128 input, 4-class output."""
#         inp = tf.keras.Input(shape=self.INPUT_SHAPE)
#         c1 = conv_block(inp, 32);  p1 = layers.MaxPooling2D(2)(c1)
#         c2 = conv_block(p1, 64);   p2 = layers.MaxPooling2D(2)(c2)
#         c3 = conv_block(p2, 128);  p3 = layers.MaxPooling2D(2)(c3)
#         c4 = conv_block(p3, 256);  p4 = layers.MaxPooling2D(2)(c4)
#         bn = conv_block(p4, 512)
#         u4 = layers.Conv2DTranspose(256, 2, strides=2, padding='same')(bn)
#         u4 = layers.concatenate([u4, c4]); d4 = conv_block(u4, 256)
#         u3 = layers.Conv2DTranspose(128, 2, strides=2, padding='same')(d4)
#         u3 = layers.concatenate([u3, c3]); d3 = conv_block(u3, 128)
#         u2 = layers.Conv2DTranspose(64, 2, strides=2, padding='same')(d3)
#         u2 = layers.concatenate([u2, c2]); d2 = conv_block(u2, 64)
#         u1 = layers.Conv2DTranspose(32, 2, strides=2, padding='same')(d2)
#         u1 = layers.concatenate([u1, c1]); d1 = conv_block(u1, 32)
#         out = layers.Conv2D(len(self.CLASSES), 1, activation='softmax')(d1)
#         self.model = Model(inp, out, name='DrivingSegmentor')
#         self.model.compile(
#             optimizer=tf.keras.optimizers.Adam(1e-4),
#             loss='sparse_categorical_crossentropy',
#             metrics=['accuracy', tf.keras.metrics.MeanIoU(num_classes=len(self.CLASSES))]
#         )
#         return self.model
#
#     def train(self, X, y, epochs=15, validation_split=0.2):
#         from tensorflow.keras.callbacks import EarlyStopping
#         return self.model.fit(X, y, epochs=epochs, validation_split=validation_split,
#                               batch_size=16,
#                               callbacks=[EarlyStopping(patience=5, restore_best_weights=True)])
#
#     def predict_mask(self, bgr_image):
#         """
#         Input: BGR uint8 image (any size)
#         Output: integer class mask at the ORIGINAL input resolution (not 128×128).
#         """
#         orig_h, orig_w = bgr_image.shape[:2]
#         rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
#         resized = cv2.resize(rgb, self.INPUT_SHAPE[:2]).astype(np.float32) / 255.0
#         batch = np.expand_dims(resized, axis=0)
#         pred = self.model.predict(batch, verbose=0)[0]    # (128, 128, n_classes)
#         small_mask = np.argmax(pred, axis=-1).astype(np.int32)
#         # Resize back to original resolution via NEAREST-NEIGHBOR
#         full_mask = cv2.resize(small_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
#         return full_mask
#
#     def colorize_mask(self, mask):
#         """integer mask (H, W) → BGR coloured (H, W, 3) using self.PALETTE."""
#         return self.PALETTE[mask]
#
#     def visualize(self, bgr_image, alpha=0.5):
#         """Run predict_mask, colorize, alpha-blend with original."""
#         mask = self.predict_mask(bgr_image)
#         colored = self.colorize_mask(mask)
#         overlay = cv2.addWeighted(bgr_image, 1.0 - alpha, colored, alpha, 0)
#         return overlay
#
#     def compute_iou(self, y_true, y_pred):
#         """Per-class IoU + mean."""
#         ious = {}
#         for c, name in enumerate(self.CLASSES):
#             intersection = np.sum((y_true == c) & (y_pred == c))
#             union = np.sum((y_true == c) | (y_pred == c))
#             ious[name] = intersection / (union + 1e-7)
#         ious['mean'] = np.mean([ious[n] for n in self.CLASSES])
#         return ious
#
#     def save(self, path): self.model.save(path)
#     def load(self, path): self.model = tf.keras.models.load_model(path)

# ─────────────────────────────────────────────
# Test runner
# ─────────────────────────────────────────────

import numpy as np
import matplotlib.pyplot as plt
import cv2
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

from modules.segmentor import DrivingSegmentor

# ─────────────────────────────────────────────
# Synthetic 4-class scene dataset
# ─────────────────────────────────────────────

def make_scene_and_mask(size=128):
    """
    Generate a synthetic dashcam scene with 4 classes.
    Class 0 = background (sky, buildings)
    Class 1 = road (lower half, grey)
    Class 2 = vehicle (rectangular blue blob on road)
    Class 3 = pedestrian (thin yellow figure)
    """
    img = np.random.randint(140, 200, (size, size, 3), dtype=np.uint8)  # bright sky/bg
    mask = np.zeros((size, size), dtype=np.int32)

    # Road (lower half)
    road_top = size // 2 + np.random.randint(-3, 3)
    img[road_top:, :, :] = np.random.randint(70, 100, (size - road_top, size, 3), dtype=np.uint8)
    mask[road_top:, :] = 1

    # Vehicle: blue rectangle
    if np.random.random() > 0.3:
        veh_x = np.random.randint(20, size - 40)
        veh_y = np.random.randint(road_top + 5, size - 30)
        veh_w = np.random.randint(20, 35)
        veh_h = np.random.randint(15, 25)
        img[veh_y:veh_y+veh_h, veh_x:veh_x+veh_w, :] = np.array([180, 50, 50], dtype=np.uint8)
        mask[veh_y:veh_y+veh_h, veh_x:veh_x+veh_w] = 2

    # Pedestrian: yellow vertical figure
    if np.random.random() > 0.3:
        ped_x = np.random.randint(10, size - 10)
        ped_y = np.random.randint(road_top, size - 25)
        img[ped_y:ped_y+25, ped_x:ped_x+5, :] = np.array([50, 200, 200], dtype=np.uint8)
        mask[ped_y:ped_y+25, ped_x:ped_x+5] = 3

    return img.astype(np.float32) / 255.0, mask

N = 256
pairs = [make_scene_and_mask() for _ in range(N)]
X = np.stack([p[0] for p in pairs])
y = np.stack([p[1] for p in pairs])

print(f"Dataset: X={X.shape}, y={y.shape}")
for cls_idx, cls_name in enumerate(DrivingSegmentor.CLASSES):
    pct = 100 * (y == cls_idx).sum() / y.size
    print(f"  Class {cls_idx} ({cls_name}): {pct:.2f}% of pixels")

sp = int(0.8 * len(X))
X_tr, X_val = X[:sp], X[sp:]
y_tr, y_val = y[:sp], y[sp:]

# ─────────────────────────────────────────────
# Build and train DrivingSegmentor
# ─────────────────────────────────────────────

seg = DrivingSegmentor()
seg.build_model()
seg.model.summary()

print("\nTraining DrivingSegmentor for 15 epochs...")
history = seg.train(X_tr, y_tr, epochs=15, validation_split=0.2)

# ─────────────────────────────────────────────
# Compute per-class IoU on val set
# ─────────────────────────────────────────────

val_preds = seg.model.predict(X_val, verbose=0)
val_pred_masks = np.argmax(val_preds, axis=-1)

ious = seg.compute_iou(y_val, val_pred_masks)
print("\n" + "="*40)
print(f"{'Class':<15} | {'IoU':>8}")
print("-"*40)
for cls_name in seg.CLASSES:
    print(f"{cls_name:<15} | {ious[cls_name]:>8.4f}")
print("-"*40)
print(f"{'mIoU':<15} | {ious['mean']:>8.4f}")
print("="*40)

# ─────────────────────────────────────────────
# Save model and overlay visualization
# ─────────────────────────────────────────────

seg.save('checkpoints/segmentor.h5')
print("Saved: checkpoints/segmentor.h5")

# Take one val image, run visualize, save
test_img_float = X_val[0]
test_img_bgr = (test_img_float * 255).astype(np.uint8)[:, :, ::-1]  # RGB→BGR

overlay = seg.visualize(test_img_bgr, alpha=0.5)
overlay_rgb = overlay[:, :, ::-1]   # BGR→RGB for matplotlib

mask = seg.predict_mask(test_img_bgr)
colored_mask = seg.colorize_mask(mask)[:, :, ::-1]   # BGR→RGB

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
axes[0].imshow(test_img_float); axes[0].set_title('Input'); axes[0].axis('off')
axes[1].imshow(y_val[0]); axes[1].set_title('Ground Truth'); axes[1].axis('off')
axes[2].imshow(colored_mask); axes[2].set_title('Predicted Mask'); axes[2].axis('off')
axes[3].imshow(overlay_rgb); axes[3].set_title('Overlay'); axes[3].axis('off')
plt.suptitle('DrivingSegmentor Output')
plt.tight_layout()
plt.savefig('outputs/segmentor_overlay.png')
plt.close()
print("Saved: outputs/segmentor_overlay.png")

# ─────────────────────────────────────────────
# Multi-resolution test
# Upscale a test image to 256×256, ensure predict_mask returns 256×256 mask
# ─────────────────────────────────────────────

big_img = cv2.resize(test_img_bgr, (256, 256))
big_mask = seg.predict_mask(big_img)
print(f"\nMulti-resolution test:")
print(f"  Input shape: {big_img.shape}")
print(f"  Output mask shape: {big_mask.shape} (should be 256×256)")
print(f"  Match: {big_mask.shape == (256, 256)}")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Per-class IoU table + mIoU
# outputs/segmentor_overlay.png saved
# Multi-resolution test: input 256×256 → mask 256×256 ✓
# ─────────────────────────────────────────────
