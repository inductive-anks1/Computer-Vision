# Lecture 06 — Assignment 3: Pipeline — Build modules/augmentation.py
# Task: Driving-specific augmentation module from scratch (NumPy + OpenCV only, no Keras).
# Prior concepts: Lecture 2 (pixel manipulation), Lecture 3 (convolution kernels for blur),
#                 Lecture 4 (BGR/RGB channel operations), Lecture 5 (data pipeline)
# Required metric: 2 saved PNG grids + mean pixel change per augmentation printed.

# ─────────────────────────────────────────────────────────────────────────────
# First: create modules/augmentation.py with the functions below.
# Then run this script to verify it works.
# ─────────────────────────────────────────────────────────────────────────────

# modules/augmentation.py should implement:
#
# import numpy as np
# import cv2
#
# def add_rain(image_bgr, intensity=0.3):
#     """
#     Simulate rain: vertical streaks + vertical motion blur.
#     Connection to Lecture 3: the vertical blur IS a convolution with a column kernel.
#
#     Steps:
#     1. Create a copy of the image
#     2. Add n_streaks = int(intensity * 50) random vertical bright lines
#        - Each streak: choose a random x-column, set pixels from y_start to y_end
#          to (200, 200, 220) (slightly blue-white rain colour)
#     3. Apply vertical motion blur using cv2.filter2D with a column kernel:
#        kernel = np.zeros((7, 1)); kernel[:, 0] = 1/7  (7-tap vertical mean)
#        This is the same convolution from Lecture 3!
#     4. Clip to [0, 255] and return as uint8
#     """
#     result = image_bgr.copy()
#     n_streaks = int(intensity * 50)
#     h, w = image_bgr.shape[:2]
#     for _ in range(n_streaks):
#         x = np.random.randint(0, w)
#         y_start = np.random.randint(0, h // 2)
#         y_end = np.random.randint(h // 2, h)
#         result[y_start:y_end, x, :] = [200, 200, 220]
#     # Vertical motion blur (connection to Lecture 3 convolution)
#     kernel = np.zeros((7, 1), dtype=np.float32)
#     kernel[:, 0] = 1.0 / 7
#     result = cv2.filter2D(result, -1, kernel)
#     return np.clip(result, 0, 255).astype(np.uint8)
#
# def add_brightness_jitter(image_bgr, low=0.5, high=1.5):
#     """
#     Simulate day/night brightness variation.
#     Connection to Lecture 4: this multiplies ALL channels (B, G, R) by the same factor.
#     Converting to HSV lets us modify only the Value channel (true brightness),
#     leaving Hue and Saturation (colour information) unchanged.
#
#     Steps:
#     1. Convert BGR → HSV: hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
#     2. Convert V channel to float32
#     3. Multiply V by random factor in [low, high]
#     4. Clip V to [0, 255]
#     5. Convert HSV → BGR and return as uint8
#     """
#     factor = np.random.uniform(low, high)
#     hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
#     hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
#     return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
#
# def add_shadow(image_bgr):
#     """
#     Simulate a shadow across part of the road.
#     Steps:
#     1. Choose a random vertical split: x_split = random int in [w//4, 3*w//4]
#     2. Choose left or right side randomly
#     3. Multiply that half's pixels by 0.5 (darken)
#     4. Return uint8
#     """
#     result = image_bgr.astype(np.float32)
#     w = image_bgr.shape[1]
#     x_split = np.random.randint(w // 4, 3 * w // 4)
#     if np.random.random() < 0.5:
#         result[:, :x_split, :] *= 0.5
#     else:
#         result[:, x_split:, :] *= 0.5
#     return np.clip(result, 0, 255).astype(np.uint8)
#
# def add_fog(image_bgr, intensity=0.4):
#     """
#     Simulate fog: blend image with white.
#     Connection to Lecture 3: this is equivalent to convolving with a uniform kernel
#     and then blending — but we use the simpler alpha compositing formula here.
#     result = image * (1 - intensity) + 255 * intensity
#     """
#     fog = np.full_like(image_bgr, 255, dtype=np.float32)
#     result = image_bgr.astype(np.float32) * (1 - intensity) + fog * intensity
#     return np.clip(result, 0, 255).astype(np.uint8)
#
# def random_horizontal_flip(image_bgr):
#     """Flip with 50% probability."""
#     if np.random.random() < 0.5:
#         return cv2.flip(image_bgr, 1)
#     return image_bgr.copy()
#
# def apply_driving_augmentation(image_bgr, augmentations=('rain', 'brightness', 'shadow', 'fog', 'flip')):
#     """Apply each enabled augmentation with 50% probability."""
#     result = image_bgr.copy()
#     aug_map = {
#         'rain': add_rain,
#         'brightness': add_brightness_jitter,
#         'shadow': add_shadow,
#         'fog': add_fog,
#         'flip': random_horizontal_flip,
#     }
#     for name in augmentations:
#         if np.random.random() < 0.5:
#             result = aug_map[name](result)
#     return result

# ─────────────────────────────────────────────
# Test runner starts here
# ─────────────────────────────────────────────

import numpy as np
import matplotlib.pyplot as plt
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
os.makedirs("outputs", exist_ok=True)

from modules.augmentation import (
    add_rain, add_brightness_jitter, add_shadow, add_fog,
    random_horizontal_flip, apply_driving_augmentation
)

# Create a synthetic day highway image (uint8 BGR)
img = np.zeros((64, 64, 3), dtype=np.uint8)
img[:, :, 0] = 130; img[:, :, 1] = 140; img[:, :, 2] = 160  # grey-blue road
img[28:32, :, :] = 220  # white lane marking
img[:20, :, 0] = 140; img[:20, :, 1] = 170; img[:20, :, 2] = 190  # sky (more blue)

# ─────────────────────────────────────────────
# PART A: Individual augmentation grid
# ─────────────────────────────────────────────

augmentations = {
    'Original': img,
    'Rain': add_rain(img, intensity=0.4),
    'Brightness': add_brightness_jitter(img, low=0.4, high=0.4),  # darken
    'Shadow': add_shadow(img),
    'Fog': add_fog(img, intensity=0.5),
    'H-Flip': random_horizontal_flip.__wrapped__(img) if hasattr(random_horizontal_flip, '__wrapped__') else img[:, ::-1, :].copy(),
}

# Print mean pixel change
print("Mean pixel values (BGR):")
print(f"{'Name':<12} | {'Mean':>8} | {'Delta':>8}")
print("-"*35)
orig_mean = img.mean()
for name, aug_img in augmentations.items():
    mean = aug_img.mean()
    delta = mean - orig_mean
    print(f"{name:<12} | {mean:>8.2f} | {delta:>+8.2f}")

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes = axes.flatten()
for i, (name, aug_img) in enumerate(augmentations.items()):
    rgb = aug_img[:, :, ::-1]  # BGR → RGB for display
    axes[i].imshow(rgb)
    axes[i].set_title(name, fontsize=10)
    axes[i].axis('off')
plt.suptitle('Driving Augmentation — Individual Effects', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/augmentation_grid.png', dpi=100)
print("\nSaved: outputs/augmentation_grid.png")
plt.show()

# ─────────────────────────────────────────────
# PART B: Stochastic variation (same image, 6 random augmentations)
# ─────────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes = axes.flatten()
axes[0].imshow(img[:, :, ::-1]); axes[0].set_title('Original'); axes[0].axis('off')
for i in range(1, 6):
    aug = apply_driving_augmentation(img, augmentations=('rain', 'brightness', 'shadow', 'fog', 'flip'))
    axes[i].imshow(aug[:, :, ::-1])
    axes[i].set_title(f'Random aug {i}')
    axes[i].axis('off')
plt.suptitle('Driving Augmentation — Stochastic Variation (same source image)', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/augmentation_stochastic.png', dpi=100)
print("Saved: outputs/augmentation_stochastic.png")
plt.show()

# ─────────────────────────────────────────────
# VERIFICATION
# ─────────────────────────────────────────────
expected = ['outputs/augmentation_grid.png', 'outputs/augmentation_stochastic.png']
print("\n--- Output File Check ---")
for path in expected:
    print(f"  {'EXISTS' if os.path.exists(path) else 'MISSING'}: {path}")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# 2 PNG filenames confirmed as saved
# Mean pixel delta table for each augmentation
# ─────────────────────────────────────────────
