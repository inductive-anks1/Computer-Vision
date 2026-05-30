# Lecture 3 — Assignment 1: Padded Convolution and Manual Max Pooling
# Type: Reproduce from scratch
# Prior lectures: Lecture 2 (convolve2d), Lecture 1 (image loading, float32)
#
# Deliverable: this file must run without errors and print all required metrics.

import numpy as np
import cv2
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))


# ─────────────────────────────────────────────────────────────────────────────
# Part A — convolve2d with padding and stride
# ─────────────────────────────────────────────────────────────────────────────

def convolve2d(image: np.ndarray,
               kernel: np.ndarray,
               padding: int = 0,
               stride: int = 1) -> np.ndarray:
    """
    Manual 2D convolution with configurable padding and stride.

    Args:
        image:   2D float32 array (H, W)
        kernel:  2D float32 array (k, k)
        padding: number of zero rows/cols added on each side
        stride:  step size of kernel movement

    Returns:
        float32 array of shape (out_h, out_w) where:
        out_h = floor((H + 2*padding - k) / stride) + 1
        out_w = floor((W + 2*padding - k) / stride) + 1
    """
    # TODO: Step 1 — add zero padding to the image if padding > 0
    # Hint: np.pad(image, padding, mode='constant', constant_values=0)
    padded = None  # replace with actual padding

    # TODO: Step 2 — compute output dimensions using the formula
    k = kernel.shape[0]
    rows, cols = image.shape  # use original shape for formula
    out_h = None  # floor((rows + 2*padding - k) / stride) + 1
    out_w = None

    # TODO: Step 3 — nested loop, same structure as Lecture 2 convolve2d
    # but now step by `stride` instead of 1
    output = np.zeros((out_h, out_w), dtype=np.float32)

    # YOUR CODE HERE

    return output


# ─────────────────────────────────────────────────────────────────────────────
# Part A test: same padding preserves spatial size
# ─────────────────────────────────────────────────────────────────────────────

def test_same_padding():
    # Load or create test image
    test_img = np.random.randint(0, 255, (50, 60), dtype=np.uint8).astype(np.float32)

    identity = np.array([[0,0,0],[0,1,0],[0,0,0]], dtype=np.float32)

    # same padding for 3x3 kernel = padding of 1
    output = convolve2d(test_img, identity, padding=1, stride=1)

    print("=== Part A: Same Padding ===")
    print(f"Input shape:  {test_img.shape}")
    print(f"Output shape: {output.shape}")

    # REQUIRED METRIC: output shape must equal input shape
    assert output is not None and output.shape == test_img.shape, \
        f"Same padding should preserve shape. Got {output.shape}, expected {test_img.shape}"
    print("PASS — same padding preserves spatial dimensions.")


# ─────────────────────────────────────────────────────────────────────────────
# Part B: stride effect on spatial resolution
# ─────────────────────────────────────────────────────────────────────────────

def test_strides():
    test_img = np.random.randint(0, 255, (100, 100), dtype=np.uint8).astype(np.float32)
    sobel_v = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)

    print("\n=== Part B: Stride Effect ===")
    print(f"Input shape: {test_img.shape}")

    # REQUIRED METRIC: output shape for stride 1, 2, 3
    for s in [1, 2, 3]:
        out = convolve2d(test_img, sobel_v, padding=0, stride=s)
        k = 3
        expected_h = (100 - k) // s + 1
        expected_w = (100 - k) // s + 1
        print(f"  stride={s}  →  output shape: {out.shape}  (formula: {expected_h}×{expected_w})")


# ─────────────────────────────────────────────────────────────────────────────
# Part C — manual max pooling
# ─────────────────────────────────────────────────────────────────────────────

def max_pool2d(feature_map: np.ndarray,
               pool_size: int = 2,
               stride: int = 2) -> np.ndarray:
    """
    Manual 2D max pooling.

    Args:
        feature_map: 2D float32 array (H, W)
        pool_size:   size of pooling window
        stride:      step size between windows

    Returns:
        float32 array of shape (out_h, out_w) where:
        out_h = floor((H - pool_size) / stride) + 1
    """
    rows, cols = feature_map.shape
    out_h = (rows - pool_size) // stride + 1
    out_w = (cols - pool_size) // stride + 1
    output = np.zeros((out_h, out_w), dtype=np.float32)

    # TODO: nested loop — at each (i, j), extract the pool_size×pool_size patch
    # and take the maximum value
    # YOUR CODE HERE

    return output


def test_max_pool():
    # Fixed input for easy manual verification
    test_map = np.array([
        [ 1,  3,  2,  4],
        [ 5,  6,  7,  8],
        [ 3,  2,  1,  0],
        [ 9,  4,  5,  2],
    ], dtype=np.float32)

    pooled = max_pool2d(test_map, pool_size=2, stride=2)

    print("\n=== Part C: Max Pooling ===")
    print(f"Input (4×4):\n{test_map}")
    print(f"Max pooled (2×2 pool, stride=2):\n{pooled}")
    print(f"Input shape: {test_map.shape}  Output shape: {pooled.shape}")

    # REQUIRED METRIC
    print(f"Max value in pooled output: {pooled.max()}")

    # Expected: top-left quadrant max=6, top-right=8, bottom-left=9, bottom-right=5
    expected = np.array([[6, 8], [9, 5]], dtype=np.float32)
    if pooled is not None and pooled.shape == expected.shape:
        diff = np.abs(pooled - expected).max()
        print(f"Max diff vs expected output: {diff}")
        if diff < 1e-5:
            print("PASS — max pooling output is correct.")
        else:
            print("FAIL — check your pooling loop.")


# ─────────────────────────────────────────────────────────────────────────────
# Run all tests
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    test_same_padding()
    test_strides()
    test_max_pool()
