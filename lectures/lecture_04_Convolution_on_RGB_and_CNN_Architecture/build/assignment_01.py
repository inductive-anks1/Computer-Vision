# Lecture 4 — Assignment 1: RGB Convolution from Scratch
# Type: Reproduce from scratch
# Prior lectures: Lecture 2 (convolve2d), Lecture 3 (padding/stride), Lecture 1 (BGR loading)
# Domain: self-driving car — colour-sensitive edge detection on road scenes
#
# Deliverable: runs without errors, prints all required metrics.

import numpy as np
import cv2
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))


# ─────────────────────────────────────────────────────────────────────────────
# Part A — RGB convolution from scratch
# ─────────────────────────────────────────────────────────────────────────────

def convolve_rgb(image: np.ndarray,
                 kernel: np.ndarray,
                 padding: int = 0,
                 stride: int = 1) -> np.ndarray:
    """
    3D convolution: (H, W, C) image × (k, k, C) kernel → (out_h, out_w) feature map.

    The operation at each (i,j):
        patch = image[i:i+k, j:j+k, :]   # shape (k, k, C) — all channels
        output[i,j] = np.sum(patch * kernel)   # sum across ALL k*k*C values

    Args:
        image:   float32 (H, W, C)
        kernel:  float32 (k, k, C) — depth MUST match image channels
        padding: zero-pad each side
        stride:  step size

    Returns:
        float32 (out_h, out_w) — single feature map
    """
    assert image.shape[2] == kernel.shape[2], \
        f"Kernel depth {kernel.shape[2]} must match image channels {image.shape[2]}"

    # TODO: Step 1 — add zero padding across H and W (NOT the channel dimension!)
    # Hint: np.pad(image, ((padding, padding), (padding, padding), (0, 0)), ...)
    if padding > 0:
        image = None  # YOUR CODE

    h, w, c = image.shape
    k = kernel.shape[0]

    # TODO: Step 2 — compute output dimensions
    out_h = None  # (h - k) // stride + 1
    out_w = None
    output = np.zeros((out_h, out_w), dtype=np.float32)

    # TODO: Step 3 — nested loops, same as Lecture 2/3 but now patch is 3D
    # patch = image[r:r+k, c_:c_+k, :]  — all channels
    # output[i, j] = np.sum(patch * kernel)
    # YOUR CODE HERE

    return output


def verify_rgb_conv(image: np.ndarray, kernel: np.ndarray) -> float:
    """
    Verify your convolve_rgb against channel-by-channel cv2.filter2D.
    Returns max absolute difference.
    """
    # Reference: apply 2D kernel to each channel separately, then sum
    k2d = kernel[:, :, 0]   # NOTE: this only works if all channels use the same kernel
    # For a proper per-channel comparison:
    ref = np.zeros(image.shape[:2], dtype=np.float32)
    for c in range(image.shape[2]):
        k_slice = kernel[:, :, c].astype(np.float32)
        ref += cv2.filter2D(image[:, :, c].astype(np.float32), cv2.CV_32F, k_slice)

    # Crop ref to valid region (cv2.filter2D includes border, our impl doesn't)
    pk = kernel.shape[0] // 2
    ref_valid = ref[pk:-pk, pk:-pk] if pk > 0 else ref

    your_out = convolve_rgb(image.astype(np.float32), kernel, padding=0, stride=1)

    if your_out is None:
        return float('inf')

    # Shapes may differ by 1 due to border handling — align
    min_h = min(your_out.shape[0], ref_valid.shape[0])
    min_w = min(your_out.shape[1], ref_valid.shape[1])
    diff = np.abs(your_out[:min_h, :min_w] - ref_valid[:min_h, :min_w])
    return float(diff.max())


# ─────────────────────────────────────────────────────────────────────────────
# Part B — Multiple kernels: colour-sensitive feature detectors
# ─────────────────────────────────────────────────────────────────────────────

def convolve_rgb_multi(image: np.ndarray,
                       kernels: list,
                       padding: int = 0,
                       stride: int = 1) -> np.ndarray:
    """
    Apply N 3D kernels to the same image.
    Returns: (out_h, out_w, N) float32 — N feature maps stacked
    """
    maps = []
    for kernel in kernels:
        fmap = convolve_rgb(image, kernel, padding=padding, stride=stride)
        maps.append(fmap)

    if any(m is None for m in maps):
        return None
    return np.stack(maps, axis=-1)   # shape (out_h, out_w, N)


def build_driving_kernels() -> dict:
    """
    Build 4 handcrafted 3x3x3 kernels for road scene analysis.
    OpenCV BGR order: channel 0 = Blue, 1 = Green, 2 = Red
    """
    sobel_v = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    sobel_h = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32)

    # Kernel 1: Red channel edge detector (brake lights, stop signs)
    # Amplify R channel (index 2 in BGR), suppress B and G
    red_edge = np.zeros((3, 3, 3), dtype=np.float32)
    red_edge[:, :, 2] = sobel_v        # R channel: detect vertical edges
    red_edge[:, :, 1] = -sobel_v * 0.3  # G channel: slightly suppress competing signal
    red_edge[:, :, 0] = -sobel_v * 0.3  # B channel: same

    # Kernel 2: Green channel edge detector (traffic lights — green phase, vegetation)
    green_edge = np.zeros((3, 3, 3), dtype=np.float32)
    green_edge[:, :, 1] = sobel_v      # G channel only
    green_edge[:, :, 2] = -sobel_v * 0.3

    # Kernel 3: Luminance edge (equal weight across all channels — like grayscale Sobel)
    lum_edge = np.zeros((3, 3, 3), dtype=np.float32)
    lum_edge[:, :, 0] = sobel_v * 0.114   # B weight (perceptual)
    lum_edge[:, :, 1] = sobel_v * 0.587   # G weight
    lum_edge[:, :, 2] = sobel_v * 0.299   # R weight

    # Kernel 4: White region detector (lane markings — all channels high and uniform)
    # A bright white pixel has high R, G, and B. Detect regions transitioning to white.
    white_detect = np.zeros((3, 3, 3), dtype=np.float32)
    white_detect[:, :, 0] = sobel_h / 3.0
    white_detect[:, :, 1] = sobel_h / 3.0
    white_detect[:, :, 2] = sobel_h / 3.0

    return {
        'red_edges':   red_edge,
        'green_edges': green_edge,
        'luminance':   lum_edge,
        'white_lane':  white_detect,
    }


def normalise_to_uint8(arr):
    lo, hi = arr.min(), arr.max()
    if hi == lo: return np.zeros_like(arr, dtype=np.uint8)
    return ((arr - lo) / (hi - lo) * 255).astype(np.uint8)


def run_part_a(image_path=None):
    """Load or synthesise a road scene image, apply RGB conv, verify vs cv2."""
    if image_path and os.path.exists(image_path):
        img_bgr = cv2.imread(image_path).astype(np.float32)
    else:
        # Synthetic road scene: grey asphalt + white lane line + red brake light
        img_bgr = np.zeros((50, 50, 3), dtype=np.float32)
        img_bgr[10:40, :, :] = 80          # grey road (B=G=R=80)
        img_bgr[10:40, :, 0] = 70
        img_bgr[10:40, :, 1] = 75
        img_bgr[20:25, :, :] = 240          # white lane marking
        img_bgr[5:10, 20:30, 2] = 220       # red brake light (R channel high)
        img_bgr[5:10, 20:30, 0] = 30
        img_bgr[5:10, 20:30, 1] = 30

    # Use a simple luminance kernel for verification (same slice in all channels)
    test_kernel = np.zeros((3, 3, 3), dtype=np.float32)
    sobel = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    test_kernel[:, :, 0] = sobel * 0.114
    test_kernel[:, :, 1] = sobel * 0.587
    test_kernel[:, :, 2] = sobel * 0.299

    diff = verify_rgb_conv(img_bgr, test_kernel)
    print("=== Part A: RGB Convolution Verification ===")
    print(f"Image shape: {img_bgr.shape}")
    print(f"Kernel shape: {test_kernel.shape}")
    # REQUIRED METRIC
    print(f"Max absolute difference vs cv2 channel-by-channel: {diff:.6f}")
    if diff < 0.01:
        print("PASS — RGB convolution matches reference.")
    else:
        print("FAIL — check your convolution loop (are you summing across all channels?).")


def run_part_b(image_path=None):
    """Apply 4 driving-oriented kernels and compare their responses."""
    if image_path and os.path.exists(image_path):
        img_bgr = cv2.imread(image_path).astype(np.float32)
    else:
        img_bgr = np.zeros((60, 60, 3), dtype=np.float32)
        img_bgr[10:50, :] = [70, 75, 80]     # grey road
        img_bgr[28:32, :] = [240, 240, 240]  # white lane marking
        img_bgr[5:12, 25:35, 2] = 220         # red brake light
        img_bgr[5:12, 25:35, 0] = 25
        img_bgr[5:12, 25:35, 1] = 25

    kernels_dict = build_driving_kernels()
    kernels_list = list(kernels_dict.values())
    names = list(kernels_dict.keys())

    feature_maps = convolve_rgb_multi(img_bgr, kernels_list, padding=0, stride=1)

    print("\n=== Part B: Colour-Sensitive Feature Maps ===")
    # REQUIRED METRIC: stats for each feature map
    print(f"{'Kernel':<15} | {'min':>8} | {'max':>8} | {'mean':>8} | {'std':>8}")
    print('-' * 56)
    if feature_maps is not None:
        for i, name in enumerate(names):
            fm = feature_maps[:, :, i]
            print(f"{name:<15} | {fm.min():>8.2f} | {fm.max():>8.2f} | {fm.mean():>8.2f} | {fm.std():>8.2f}")

        # Visualise
        fig, axes = plt.subplots(1, 5, figsize=(18, 3))
        axes[0].imshow(cv2.cvtColor(img_bgr.astype(np.uint8), cv2.COLOR_BGR2RGB))
        axes[0].set_title('Input (BGR→RGB)')
        axes[0].axis('off')
        for i, name in enumerate(names):
            axes[i+1].imshow(normalise_to_uint8(feature_maps[:, :, i]), cmap='gray')
            axes[i+1].set_title(name)
            axes[i+1].axis('off')
        plt.suptitle('Part B: 4 colour-sensitive driving kernels', fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(__file__), 'part_b_rgb_kernels.png'), dpi=100)
        plt.show()


if __name__ == '__main__':
    image_path = None  # e.g. '../../../data/raw/road_scene.jpg'
    run_part_a(image_path)
    run_part_b(image_path)
