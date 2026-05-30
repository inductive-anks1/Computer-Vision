# Lecture 4 — Assignment 3: Pipeline Integration
# Type: Extend modules/feature_extractor.py with RGB support
# Prior lectures: Lecture 2 (feature_extractor base), Lecture 3 (padded conv, max pool)
# Domain: self-driving car — colour-sensitive feature extraction for driving scenes
#
# This file tests your updated feature_extractor.py.
# All implementation goes in modules/feature_extractor.py.

import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from modules.data_loader import load_image


def make_synthetic_driving_scenes():
    """Create 3 synthetic driving scene images for testing."""
    scenes = []

    # Scene 1: clear road with white lane markings
    s1 = np.zeros((80, 80, 3), dtype=np.uint8)
    s1[:, :] = [70, 75, 80]          # grey asphalt (BGR)
    s1[35:45, :] = [230, 230, 230]   # white lane line
    scenes.append(('clear_road', s1))

    # Scene 2: red brake light visible ahead
    s2 = np.zeros((80, 80, 3), dtype=np.uint8)
    s2[:, :] = [60, 65, 70]          # asphalt
    s2[35:45, :] = [220, 220, 220]   # lane line
    s2[10:25, 30:50, 0] = 30         # brake light — low B
    s2[10:25, 30:50, 1] = 30         # brake light — low G
    s2[10:25, 30:50, 2] = 220        # brake light — high R
    scenes.append(('brake_light', s2))

    # Scene 3: green traffic light
    s3 = np.zeros((80, 80, 3), dtype=np.uint8)
    s3[:, :] = [65, 70, 75]
    s3[10:25, 35:45, 0] = 30         # traffic light box
    s3[10:25, 35:45, 1] = 200        # green light — high G
    s3[10:25, 35:45, 2] = 30
    scenes.append(('green_light', s3))

    return scenes


def run_pipeline_test(image_paths=None):
    """
    Test extract_driving_features() from feature_extractor.py on 3 images.
    """
    try:
        from modules.feature_extractor import extract_driving_features
    except ImportError as e:
        print(f"ImportError: {e}")
        print("Make sure extract_driving_features is implemented in modules/feature_extractor.py")
        return

    if image_paths:
        scenes = [(os.path.basename(p), load_image(p))
                  for p in image_paths if os.path.exists(p)]
    else:
        scenes = make_synthetic_driving_scenes()

    print("=== Assignment 3: Colour-Sensitive Driving Feature Extraction ===\n")
    print(f"{'Image':<15} | {'Feature':<15} | {'Shape':>12} | {'% > 128':>10}")
    print('-' * 60)

    all_results = {}
    for scene_name, img in scenes:
        result = extract_driving_features(img)
        if result is None:
            print(f"{scene_name:<15} | extract_driving_features returned None — implement it first")
            continue

        scene_stats = {}
        for feat_name, feat_map in result.items():
            if feat_map is not None:
                pct = (feat_map > 128).mean() * 100
                # REQUIRED METRIC
                print(f"{scene_name:<15} | {feat_name:<15} | {str(feat_map.shape):>12} | {pct:>9.2f}%")
                scene_stats[feat_name] = pct
            else:
                print(f"{scene_name:<15} | {feat_name:<15} | {'None':>12}")
        all_results[scene_name] = scene_stats

    # Analysis: which scene had highest red_edges response?
    if all_results and 'red_edges' in next(iter(all_results.values()), {}):
        print("\n=== Red Edges Response (higher = more red features in frame) ===")
        for scene, stats in all_results.items():
            print(f"  {scene:<15}: {stats.get('red_edges', 0):.2f}%")
        best = max(all_results.items(), key=lambda x: x[1].get('red_edges', 0))
        print(f"\n  Highest red_edges: '{best[0]}' — consistent with brake lights or stop sign")


# ─────────────────────────────────────────────────────────────────────────────
# What to add to modules/feature_extractor.py
# ─────────────────────────────────────────────────────────────────────────────
#
# def convolve_rgb(image, kernel, padding=0, stride=1):
#     """3D convolution. image: (H,W,C). kernel: (k,k,C). Returns (out_h, out_w)."""
#
# def extract_rgb_features(image, kernels):
#     """Apply N kernels to RGB image. Returns (out_h, out_w, N)."""
#
# def detect_red_regions(image):
#     """
#     Amplify R channel edges, suppress G and B.
#     Use a (3,3,3) kernel where:
#         kernel[:,:,2] = Sobel_V  (R — amplify)
#         kernel[:,:,1] = -Sobel_V * 0.3 (G — suppress)
#         kernel[:,:,0] = -Sobel_V * 0.3 (B — suppress)
#     Return normalised uint8 feature map.
#     """
#
# def extract_driving_features(image):
#     """
#     Apply 3 kernels:
#     1. 'red_edges':    detect red-channel transitions
#     2. 'luminance':    detect brightness edges (perceptual weights)
#     3. 'white_regions': detect bright white features (lane markings)
#     Return dict: {'red_edges': ..., 'luminance': ..., 'white_regions': ...}
#     Each value: normalised uint8 feature map.
#     """


if __name__ == '__main__':
    image_paths = [
        '../../../data/raw/image1.jpg',
        '../../../data/raw/image2.jpg',
        '../../../data/raw/image3.jpg',
    ]
    run_pipeline_test(image_paths)
