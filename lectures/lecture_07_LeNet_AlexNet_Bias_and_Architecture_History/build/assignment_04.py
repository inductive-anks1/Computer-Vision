# Lecture 07 — Assignment 4: Research — AlexNet Paper + LRN + Architecture Table
# Task: Read AlexNet paper Sections 3-4. Implement LRN from the formula. Build architecture history table.
# Prior concepts: All prior lectures (Lectures 1-7)
# Required metric: LRN input/output max ratio, full architecture comparison table

import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# PART A: Read the AlexNet paper FIRST
# URL: https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf
#
# READ before writing any code:
# - Section 3.1: ReLU Nonlinearity — note the 6× faster training claim
# - Section 3.3: Local Response Normalization — copy the formula on paper
# - Section 3.4: Overlapping Pooling — note the marginal improvement
# - Section 4.1: Data Augmentation — identify the 2 techniques
# - Section 4.2: Dropout — note the "doubles iterations" claim
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# PART B: Implement Local Response Normalization
# From AlexNet Section 3.3:
#
# b[x,y,i] = a[x,y,i] / ( k + alpha * sum_{j=max(0,i-n//2)}^{min(N-1,i+n//2)} a[x,y,j]^2 )^beta
#
# Parameters from AlexNet paper: k=2, n=5, alpha=1e-4, beta=0.75
# ─────────────────────────────────────────────

def local_response_normalization(feature_map, n=5, alpha=1e-4, beta=0.75, k=2.0):
    """
    Implements LRN as in AlexNet Section 3.3.

    feature_map: np.ndarray, shape (H, W, C), float32
    n: number of adjacent channels to normalize over
    alpha: scaling parameter
    beta: exponent
    k: bias constant (prevents division by zero)

    Returns: normalized feature map, same shape as input
    """
    H, W, C = feature_map.shape
    output = np.zeros_like(feature_map)

    # TODO: For each position (x, y) and channel i:
    #   1. Find the range of channels j: from max(0, i - n//2) to min(C-1, i + n//2)
    #   2. Compute the sum of squared activations over that range
    #   3. Apply the normalization formula

    for i in range(C):
        # Channel range for normalization
        j_start = max(0, i - n // 2)
        j_end = min(C - 1, i + n // 2)

        # TODO: Sum squared activations over channels j_start to j_end (inclusive)
        # sum_sq = np.sum(feature_map[:, :, j_start:j_end+1] ** 2, axis=2)

        # TODO: Apply formula
        # output[:, :, i] = feature_map[:, :, i] / (k + alpha * sum_sq) ** beta

        pass  # remove this once you implement the above

    return output

# ─────────────────────────────────────────────
# Test LRN on a synthetic feature map
# ─────────────────────────────────────────────

print("="*50)
print("PART B: LRN Implementation Test")
print("="*50)

# Simulate first-layer feature map: (14, 14, 96) as in AlexNet after Conv1
np.random.seed(42)
feature_map = np.random.uniform(0, 3, (14, 14, 96)).astype(np.float32)

# Apply LRN with AlexNet defaults
normalized = local_response_normalization(feature_map, n=5, alpha=1e-4, beta=0.75, k=2.0)

if normalized.sum() > 0:  # check implementation is non-trivial
    input_max = feature_map.max()
    output_max = normalized.max()
    input_mean = feature_map.mean()
    output_mean = normalized.mean()
    reduction_ratio = output_max / input_max

    print(f"Input  — max: {input_max:.4f}, mean: {input_mean:.4f}")
    print(f"Output — max: {output_max:.4f}, mean: {output_mean:.4f}")
    print(f"Reduction ratio (output_max / input_max): {reduction_ratio:.4f}")
    print(f"Expected: output should always be ≤ input (LRN only normalizes, never amplifies)")
    assert output_max <= input_max + 0.001, "LRN output should be ≤ input for these parameters"
    print("✓ LRN implementation verified")
else:
    print("⚠ LRN returns zeros — implement the formula in the function above.")

# Visualize LRN effect on a single channel
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(feature_map[:, :, 0], cmap='hot'); axes[0].set_title('Before LRN (Ch 0)'); axes[0].colorbar = plt.colorbar(axes[0].images[0], ax=axes[0])
axes[1].imshow(normalized[:, :, 0], cmap='hot'); axes[1].set_title('After LRN (Ch 0)')
plt.suptitle('Local Response Normalization — AlexNet Section 3.3')
plt.tight_layout(); plt.savefig('outputs/lrn_visualization.png')
print("Saved: outputs/lrn_visualization.png")
plt.show()

# ─────────────────────────────────────────────
# PART C: Architecture Comparison Table
# ─────────────────────────────────────────────

print("\n" + "="*100)
print("PART C: Architecture History Comparison Table")
print("="*100)

# TODO: Fill in all the values in the table below.
# The first two rows are filled. Complete the remaining rows.
# For "your backbone", use the actual values from your Lecture 5 backbone_v1.

architectures = [
    # (name, year, params, depth, kernel_desc, pooling, regularization, imagenet_top5)
    ("LeNet-5",         1998, "~60K",   5, "5×5",         "AvgPool",  "None",              "N/A (MNIST)"),
    ("AlexNet",         2012, "~60M",   8, "11→5→3×3",    "MaxPool",  "Dropout+LRN",       "15.3%"),
    ("Your backbone_v1",2024, "???",    "?", "3×3",        "MaxPool",  "???",               "N/A (Synthetic)"),
    # TODO: Add rows for VGGNet, GoogLeNet, ResNet (for self-study — look up the values)
    # ("VGGNet-16",     2014, "~138M",  16, "3×3 only",   "MaxPool",  "Dropout",           "7.3%"),
    # ("GoogLeNet",     2014, "~6.8M",  22, "1×1,3×3,5×5","MaxPool",  "None",              "6.7%"),
    # ("ResNet-50",     2015, "~25M",   50, "1×1,3×3,1×1","MaxPool",  "BatchNorm",         "5.25%"),
]

print(f"\n{'Architecture':<20}|{'Year':>6}|{'Params':>8}|{'Depth':>6}|{'Kernels':>12}|{'Pooling':>8}|{'Regularization':>16}|{'ImageNet top-5':>16}")
print("-"*105)
for row in architectures:
    name, year, params, depth, kernels, pool, reg, top5 = row
    print(f"{name:<20}|{year:>6}|{params:>8}|{str(depth):>6}|{kernels:>12}|{pool:>8}|{reg:>16}|{top5:>16}")
print("="*105)

# ─────────────────────────────────────────────
# PART D: Written analysis (fill in the comments)
# Read the paper first, then answer these from your own understanding.
# ─────────────────────────────────────────────

# Q1: In Section 3.3, AlexNet claims LRN "aids generalization."
#     But VGGNet (2014) abandoned LRN saying it "does not improve performance."
#     What does this tell you about trusting improvement claims from single experiments?
# A1: TODO

# Q2: AlexNet uses 11×11 kernels in Conv1. Why was this needed for 224×224 input?
#     If you use a 64×64 input instead (as in your self-driving backbone),
#     what kernel size is appropriate for the first layer?
# A2: TODO

# Q3: AlexNet's FC6 has 37.7M parameters. Your backbone_v1 uses GlobalAveragePooling.
#     How many parameters does the equivalent Dense layer in your backbone have?
#     Why is GAP dramatically more parameter-efficient?
# A3: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# LRN test: input max / output max / reduction ratio
# Full architecture comparison table (with backbone_v1 values filled in)
# One-sentence answer to Q2 (why 11×11 in AlexNet, and what's appropriate for 64×64)
# ─────────────────────────────────────────────
