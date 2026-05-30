# Lecture 3 — Assignment 3: Pipeline Integration
# Type: Extend modules/feature_extractor.py
# Prior lectures: Lecture 2 (feature_extractor base), Lecture 1 (data_loader), this lecture's A1
#
# This file tests your updated feature_extractor.py.
# All actual implementation goes in modules/feature_extractor.py.

import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from modules.data_loader import load_image
from modules.feature_extractor import (
    apply_kernel_padded,
    max_pool,
    extract_feature_vector,
)


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Cosine similarity between two L2-normalised vectors."""
    return float(np.dot(v1, v2))


def run_pipeline_test(image_paths: list):
    """
    For each image: extract feature vector, print shape and L2 norm.
    For each pair: print cosine similarity.
    """
    if not image_paths:
        print("No images provided. Using synthetic test images.")
        # Create 3 synthetic images with different content
        imgs = []
        # Image 1: bright horizontal stripes
        img1 = np.zeros((64, 64, 3), dtype=np.uint8)
        img1[::8, :] = 200
        imgs.append(img1)
        # Image 2: similar horizontal stripes (should be similar to img1)
        img2 = np.zeros((64, 64, 3), dtype=np.uint8)
        img2[::8, :] = 180
        imgs.append(img2)
        # Image 3: vertical stripes (different from both)
        img3 = np.zeros((64, 64, 3), dtype=np.uint8)
        img3[:, ::8] = 200
        imgs.append(img3)
    else:
        imgs = [load_image(p) for p in image_paths if os.path.exists(p)]
        if not imgs:
            print("Image files not found. Using synthetic images.")
            return run_pipeline_test([])

    print("=== Assignment 3: Feature Vector Pipeline ===\n")
    vectors = []
    for i, img in enumerate(imgs):
        vec = extract_feature_vector(img)
        if vec is not None:
            l2_norm = np.linalg.norm(vec)
            print(f"Image {i+1}:")
            print(f"  Input shape:       {img.shape}")
            print(f"  Feature vec shape: {vec.shape}")
            print(f"  L2 norm:           {l2_norm:.6f}  (should be 1.0 after normalisation)")
            vectors.append(vec)
        else:
            print(f"Image {i+1}: extract_feature_vector returned None — implement it first.")

    if len(vectors) >= 2:
        print("\n=== REQUIRED METRIC: Cosine Similarity Between Image Pairs ===")
        names = [f"Image {i+1}" for i in range(len(vectors))]
        for i in range(len(vectors)):
            for j in range(i+1, len(vectors)):
                sim = cosine_similarity(vectors[i], vectors[j])
                print(f"  sim({names[i]}, {names[j]}) = {sim:.4f}")
        print("\n  Values near 1.0 = similar images")
        print("  Values near 0.0 = dissimilar images")
        print("\n  Add a comment in your code explaining what you observe.")


# ─────────────────────────────────────────────────────────────────────────────
# What to add to modules/feature_extractor.py
# ─────────────────────────────────────────────────────────────────────────────
#
# def apply_kernel_padded(image, kernel, padding=0, stride=1):
#     """Apply any kernel with configurable padding and stride. Returns float32."""
#     # Use your convolve2d from assignment_01.py
#
# def max_pool(feature_map, pool_size=2, stride=2):
#     """Max pool a 2D feature map. Returns float32."""
#     # Use your max_pool2d from assignment_01.py
#
# def extract_feature_vector(image):
#     """
#     Mini feature extractor:
#     1. Convert to grayscale (perceptual formula — not cv2.cvtColor)
#     2. Apply Sobel V and Sobel H with same padding (p=1, s=1)
#     3. Compute gradient magnitude = sqrt(Gx^2 + Gy^2)
#     4. Apply 2x2 max pool (stride=2) twice
#     5. Flatten to 1D
#     6. L2-normalise: vector = vector / np.linalg.norm(vector)
#     Return: 1D float32 array
#     """


if __name__ == '__main__':
    # Replace with paths to your actual images in data/raw/
    image_paths = [
        '../../../data/raw/image1.jpg',
        '../../../data/raw/image2.jpg',
        '../../../data/raw/image3.jpg',
    ]
    run_pipeline_test(image_paths)
