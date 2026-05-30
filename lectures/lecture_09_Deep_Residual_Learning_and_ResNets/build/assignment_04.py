# Lecture 09 — Assignment 4: Research — Read Paper + Projection Shortcut Math + Architecture Table
# Task: ResNet paper sections 1+3+4. Verify projection shortcut. Build complete arch table.
# Prior: Lectures 3(output size), 7(arch table), 8-9(TL strategies)
# Required: shortcut verification, complete architecture table, 3 written answers

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import os

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# PART A: Read the ResNet Paper FIRST
# URL: https://arxiv.org/abs/1512.03385
# MANDATORY sections:
#   - Section 1 (Introduction): 3 paragraphs on degradation
#   - Section 3.1 (Residual Learning): F(x) + x formulation
#   - Section 3.2 (Identity vs Shortcut Mapping)
#   - Table 1 (Architecture specs)
#   - Figure 4 (plain-18 vs ResNet-18, plain-34 vs ResNet-34 on ImageNet)
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# PART B: Projection Shortcut Math
# ─────────────────────────────────────────────

def projection_shortcut_math():
    """
    Verify projection shortcut shapes for the transition from stage 2 to stage 3 in ResNet-50.
    Input:  (batch, 56, 56, 64)   — end of stage 2 (conv2_x output)
    Target: (batch, 28, 28, 256)  — beginning of stage 3 (conv3_x first block output)

    The conv path:
      1×1 conv (64 filters, stride=2): (56,56,64) → ???
      3×3 conv (64 filters, stride=1, same): ??? → ???
      1×1 conv (256 filters, stride=1): ??? → (28, 28, 256)

    The shortcut path:
      1×1 conv (256 filters, stride=2): (56,56,64) → ???
    """
    print("="*60)
    print("PART B: Projection Shortcut Shape Verification")
    print("="*60)

    # TODO: Manual calculation
    # Use output size formula: floor((n + 2p - k) / s) + 1
    # For 1×1 conv, stride=2, no padding on input (56, 56, 64):
    # H_out = floor((56 - 1 + 0) / 2) + 1 = ?
    # C_out = 256 filters
    H_out = None  # TODO: compute (56 - 1 + 0) // 2 + 1
    print(f"\nManual calculation:")
    print(f"  Input:  (56, 56, 64)")
    print(f"  Shortcut 1×1 conv (256 filters, stride=2):")
    print(f"  H_out = floor((56 - 1 + 0) / 2) + 1 = {H_out}")
    print(f"  Expected output: (28, 28, 256)")

    # Verify in Keras
    inp = tf.keras.Input(shape=(56, 56, 64))

    # Conv path (bottleneck)
    x = layers.Conv2D(64, 1, strides=2, padding='same', use_bias=False)(inp)  # 1×1 reduce
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, 3, strides=1, padding='same', use_bias=False)(x)    # 3×3 process
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(256, 1, strides=1, padding='same', use_bias=False)(x)   # 1×1 expand
    x = layers.BatchNormalization()(x)
    conv_path_shape = x.shape[1:]

    # Projection shortcut
    shortcut = layers.Conv2D(256, 1, strides=2, use_bias=False)(inp)
    shortcut = layers.BatchNormalization()(shortcut)
    shortcut_shape = shortcut.shape[1:]

    # Add — must have same shape
    try:
        out = layers.Add()([x, shortcut])
        out = layers.Activation('relu')(out)
        output_shape = out.shape[1:]
        add_success = "✓"
    except Exception as e:
        output_shape = f"FAILED: {e}"
        add_success = "✗"

    print(f"\nKeras verification:")
    print(f"  Input tensor:      {inp.shape[1:]}")
    print(f"  Conv path output:  {conv_path_shape}  {'✓' if conv_path_shape == (28,28,256) else '✗'}")
    print(f"  Shortcut output:   {shortcut_shape}   {'✓' if shortcut_shape == (28,28,256) else '✗'}")
    print(f"  After Add():       {output_shape}  {add_success}")

    print("\nConclusion:")
    if conv_path_shape == shortcut_shape:
        print(f"  ✓ Both paths produce {conv_path_shape} — Add() works!")
    else:
        print(f"  ✗ Shape mismatch: conv={conv_path_shape} vs shortcut={shortcut_shape}")

    return conv_path_shape, shortcut_shape

conv_shape, skip_shape = projection_shortcut_math()

# ─────────────────────────────────────────────
# PART C: Architecture Comparison Table
# (extend from Lectures 7+8 assignments)
# ─────────────────────────────────────────────

print("\n\n" + "="*110)
print("PART C: Complete Architecture History Table")
print("="*110)

architectures = [
    # (name, year, params, depth, block_type, skip_conn, imagenet_top5, notes)
    ("LeNet-5",          1998, "~60K",   5,  "—",              "No",  "N/A (MNIST)",  "AvePool, tanh"),
    ("AlexNet",          2012, "~60M",   8,  "—",              "No",  "15.3%",        "ReLU, Dropout, LRN"),
    ("VGGNet-16",        2014, "~138M",  16, "Conv(3×3)×2-3",  "No",  "7.3%",         "Flatten+FC"),
    ("plain-34",         2015, "~22M",   34, "Conv(3×3)",      "No",  "10.02%",       "Degradation!"),
    ("ResNet-34",        2015, "~21M",   34, "BasicBlock",     "Yes", "7.73%",        "Beats plain-34 AND VGG16"),
    ("ResNet-50",        2015, "~25M",   50, "Bottleneck",     "Yes", "6.71%",        "GAP, 1×1→3×3→1×1"),
    ("ResNet-101",       2015, "~44M",   101,"Bottleneck",     "Yes", "6.05%",        "23 blocks in stage4"),
    ("ResNet-152",       2015, "~60M",   152,"Bottleneck",     "Yes", "5.71%",        "Lowest top-5 in 2015"),
    ("Your backbone_v3", 2026, "~25M",   50, "Bottleneck TL",  "Yes", "N/A (SD)",     "ResNet50 + TL"),
]

print(f"\n{'Architecture':<18}|{'Year':>6}|{'Params':>8}|{'Depth':>6}|{'Block':>15}|{'Skip':>5}|{'Top-5 err':>10}|{'Notes'}")
print("-"*95)
for row in architectures:
    name, year, params, depth, block, skip, top5, notes = row
    print(f"{name:<18}|{year:>6}|{params:>8}|{str(depth):>6}|{block:>15}|{skip:>5}|{top5:>10}|{notes}")
print("="*95)

# ─────────────────────────────────────────────
# PART D: Written Analysis
# ─────────────────────────────────────────────

print("\n\n--- PART D: Written Analysis ---")

# D1: From Figure 4 (paper): plain-34 has HIGHER training error than plain-18.
#     Explain why this is the degradation problem, NOT overfitting.
# A1: TODO (2 sentences)

# D2: The paper offers Option A (zero-pad shortcuts), Option B (projection for downsample only),
#     Option C (all shortcuts are projection). Option B performed best.
#     Why would Option C (all projections) NOT be the best?
# A2: TODO (hint: extra parameters + no benefit from projections when identity works)

# D3: For real-time self-driving (30fps, <5ms inference per frame), ResNet-50 takes ~15ms.
#     What 3 modifications would make a ResNet faster while keeping skip connections?
# A3: TODO (hint: MobileNet depthwise separable, fewer stages, smaller filter counts)

# D4 (bonus): From your projection shortcut verification above:
#     The shortcut uses 1×1 conv with stride=2 (no padding). The formula gives exactly 28.
#     What would happen if stride=2 and the input size were ODD (e.g., 55×55)?
#     floor((55-1+0)/2)+1 = floor(54/2)+1 = 27+1 = 28 — still 28!
#     What does this tell you about why ResNet uses stride-2 downsampling instead of MaxPool?
# A4: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Projection shortcut verification (all shapes verified ✓)
# Complete architecture table
# Answers to D1, D2, D3
# ─────────────────────────────────────────────
