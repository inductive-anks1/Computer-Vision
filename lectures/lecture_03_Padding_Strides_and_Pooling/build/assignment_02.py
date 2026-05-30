# Lecture 3 — Assignment 2: Visualising Padding, Stride, and Pooling Effects
# Type: Modify & Experiment
# Prior lectures: Lecture 2 (kernels, normalisation), Lecture 1 (histograms), Assignment 1 (convolve2d)
#
# Deliverable: this file must run without errors and print all required metrics.

import numpy as np
import cv2
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

# Import your functions from Assignment 1 of this lecture
from lectures.lecture_03.build.assignment_01 import convolve2d, max_pool2d


def normalise_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Min-max normalise float array to [0, 255] uint8."""
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max == arr_min:
        return np.zeros_like(arr, dtype=np.uint8)
    return ((arr - arr_min) / (arr_max - arr_min) * 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Part A — padding effect on border pixels
# ─────────────────────────────────────────────────────────────────────────────

def part_a_padding_effect(image_path: str = None):
    """
    Compare Sobel V with padding=0 vs padding=1.
    Show that padded version has edge response at the image border.
    """
    # Load a real image or use synthetic
    if image_path and os.path.exists(image_path):
        bgr = cv2.imread(image_path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        # Synthetic: bright square on dark background — strong edges at border
        gray = np.zeros((80, 80), dtype=np.float32)
        gray[5:75, 5:75] = 200
        gray[0, :] = 200  # put a feature right at the border

    sobel_v = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)

    # no padding
    out_no_pad = convolve2d(gray, sobel_v, padding=0, stride=1)
    # same padding (p=1 for k=3)
    out_padded = convolve2d(gray, sobel_v, padding=1, stride=1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].imshow(gray, cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')

    axes[1].imshow(normalise_to_uint8(out_no_pad), cmap='gray')
    axes[1].set_title(f'Sobel V — no padding\nshape: {out_no_pad.shape}')
    axes[1].axis('off')

    if out_padded is not None:
        axes[2].imshow(normalise_to_uint8(out_padded), cmap='gray')
        axes[2].set_title(f'Sobel V — same padding\nshape: {out_padded.shape}')
        axes[2].axis('off')

    plt.suptitle('Part A: Padding effect on border pixels', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), 'part_a_padding.png'), dpi=100)
    plt.show()

    # REQUIRED METRIC: mean edge intensity in top-left 10×10 region
    if out_padded is not None:
        border_no_pad = out_no_pad[:min(10, out_no_pad.shape[0]), :min(10, out_no_pad.shape[1])]
        border_padded = out_padded[:10, :10]
        print("\n=== Part A: Border Region Edge Intensity ===")
        print(f"No padding — top-left 10x10 mean: {np.abs(border_no_pad).mean():.2f}")
        print(f"Same padding — top-left 10x10 mean: {np.abs(border_padded).mean():.2f}")
        print("(Padded version should show non-zero edge response at the border)")


# ─────────────────────────────────────────────────────────────────────────────
# Part B — stride effect on spatial resolution
# ─────────────────────────────────────────────────────────────────────────────

def part_b_stride_effect(image_path: str = None):
    """
    Show Sobel V output at stride = 1, 2, 3, 4.
    Print output sizes and verify against formula.
    """
    if image_path and os.path.exists(image_path):
        bgr = cv2.imread(image_path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        gray = np.zeros((100, 100), dtype=np.float32)
        gray[20:80, 20:80] = 200

    sobel_v = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    strides = [1, 2, 3, 4]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    print("\n=== Part B: Stride Effect on Spatial Resolution ===")
    print(f"{'Stride':>8} | {'Output Shape':>15} | {'Pixel Count':>12} | {'Formula':>15}")
    print('-' * 58)

    for idx, s in enumerate(strides):
        out = convolve2d(gray, sobel_v, padding=0, stride=s)
        k = 3
        expected_h = (gray.shape[0] - k) // s + 1
        expected_w = (gray.shape[1] - k) // s + 1

        if out is not None:
            pixel_count = out.shape[0] * out.shape[1]
            print(f"{s:>8} | {str(out.shape):>15} | {pixel_count:>12} | {expected_h}×{expected_w}")

            axes[idx].imshow(normalise_to_uint8(out), cmap='gray')
            axes[idx].set_title(f'stride={s}\n{out.shape}')
            axes[idx].axis('off')

    # REQUIRED METRIC: pixel counts are printed in the table above
    plt.suptitle('Part B: Stride effect on output resolution', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), 'part_b_strides.png'), dpi=100)
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Part C — max pool vs average pool
# ─────────────────────────────────────────────────────────────────────────────

def avg_pool2d(feature_map: np.ndarray,
               pool_size: int = 2,
               stride: int = 2) -> np.ndarray:
    """
    Manual average pooling — same interface as max_pool2d.
    At each window, take the mean instead of the max.
    """
    rows, cols = feature_map.shape
    out_h = (rows - pool_size) // stride + 1
    out_w = (cols - pool_size) // stride + 1
    output = np.zeros((out_h, out_w), dtype=np.float32)

    # TODO: nested loop — take np.mean of each pool_size×pool_size patch
    # YOUR CODE HERE

    return output


def part_c_pooling_comparison(image_path: str = None):
    """
    Compare max pooling vs average pooling on a Sobel edge map.
    """
    if image_path and os.path.exists(image_path):
        bgr = cv2.imread(image_path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        gray = np.zeros((60, 60), dtype=np.float32)
        gray[10:50, 10:50] = 200

    sobel_v = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    edge_map = convolve2d(gray, sobel_v, padding=0, stride=1)

    if edge_map is None:
        print("convolve2d not yet implemented — skipping Part C")
        return

    max_pooled = max_pool2d(edge_map, pool_size=2, stride=2)
    avg_pooled = avg_pool2d(edge_map, pool_size=2, stride=2)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(normalise_to_uint8(edge_map), cmap='gray')
    axes[0].set_title(f'Edge map\n{edge_map.shape}')
    axes[0].axis('off')

    if max_pooled is not None:
        axes[1].imshow(normalise_to_uint8(max_pooled), cmap='gray')
        axes[1].set_title(f'Max pooled\n{max_pooled.shape}')
        axes[1].axis('off')

    if avg_pooled is not None:
        axes[2].imshow(normalise_to_uint8(avg_pooled), cmap='gray')
        axes[2].set_title(f'Avg pooled\n{avg_pooled.shape}')
        axes[2].axis('off')

    plt.suptitle('Part C: Max pool vs Average pool', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), 'part_c_pooling.png'), dpi=100)
    plt.show()

    # REQUIRED METRIC: std of max-pooled vs avg-pooled output
    print("\n=== Part C: Pooling Comparison ===")
    if max_pooled is not None:
        print(f"Max pooled  — std: {max_pooled.std():.2f}, max: {max_pooled.max():.2f}")
    if avg_pooled is not None:
        print(f"Avg pooled  — std: {avg_pooled.std():.2f}, max: {avg_pooled.max():.2f}")
    print("Expected: max-pooled has higher std (preserves peaks); avg-pooled is smoother")


# ─────────────────────────────────────────────────────────────────────────────
# Written analysis (complete these in the comment block below)
# ─────────────────────────────────────────────────────────────────────────────

"""
WRITTEN ANALYSIS — complete after running the experiments above.

Q1: If you want to preserve spatial detail and only detect rough edge locations,
    which pooling do you choose: max or average? Why?

    YOUR ANSWER:

Q2: A stride=2 convolution vs stride=1 conv + 2×2 max pool — both halve spatial size.
    What is the key difference in how they downsample?

    YOUR ANSWER:

"""

if __name__ == '__main__':
    # You can optionally pass a real image path here
    image_path = None  # e.g., '../../../data/raw/your_image.jpg'

    part_a_padding_effect(image_path)
    part_b_stride_effect(image_path)
    part_c_pooling_comparison(image_path)
