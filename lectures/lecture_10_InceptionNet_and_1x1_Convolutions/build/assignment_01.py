# Lecture 10 — Assignment 1: Reproduce — Inception Module + 10× Compute Reduction Math
# Task: Build naive vs real Inception module. Verify the 10× compute reduction from the slides.
# Prior: Lecture 4 (params), Lecture 8 (3×3 kernel argument), Lecture 9 (functional API)
# Self-driving use case: Multi-scale traffic sign classification (signs at varying distances)
# Required metric: compute reduction factor table + shape verification

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import os

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# PART A: Naive Inception module (no 1×1 reduction)
# ─────────────────────────────────────────────

def naive_inception(x, f_1x1, f_3x3, f_5x5):
    """
    Naive Inception — 5×5 and 3×3 convs operate directly on full input channels.
    This is computationally expensive (the disaster the slides describe).

    Branches:
      1×1 conv with f_1x1 filters
      3×3 conv with f_3x3 filters (directly on input)
      5×5 conv with f_5x5 filters (directly on input)
      3×3 maxpool (preserves all input channels — adds to output size!)
    Concatenate all 4 along channel axis.
    """
    # TODO: Implement all 4 branches and concatenate
    # All branches must produce outputs with the same H, W as the input
    # Use padding='same', stride=1 for all convs and the pool
    # b1 = layers.Conv2D(f_1x1, 1, padding='same', activation='relu')(x)
    # b2 = layers.Conv2D(f_3x3, 3, padding='same', activation='relu')(x)
    # b3 = layers.Conv2D(f_5x5, 5, padding='same', activation='relu')(x)
    # b4 = layers.MaxPooling2D(3, strides=1, padding='same')(x)
    # output = layers.concatenate([b1, b2, b3, b4], axis=-1)

    # --- YOUR CODE HERE ---
    pass

# ─────────────────────────────────────────────
# PART B: Real Inception module (with 1×1 reduction)
# Matches the class notebook's implementation
# ─────────────────────────────────────────────

def inception_module(x, f_1x1, f_3x3_reduce, f_3x3, f_5x5_reduce, f_5x5, f_pool_proj):
    """
    Real Inception module with 1×1 dimensionality reduction.

    Branch 1: 1×1 conv
    Branch 2: 1×1 reduce → 3×3 conv
    Branch 3: 1×1 reduce → 5×5 conv
    Branch 4: 3×3 maxpool → 1×1 project
    Concatenate along channel axis.
    """
    # TODO: Implement all 4 branches with 1×1 reduction where needed
    # b1 = layers.Conv2D(f_1x1, 1, padding='same', activation='relu')(x)
    # b2 = layers.Conv2D(f_3x3_reduce, 1, padding='same', activation='relu')(x)
    # b2 = layers.Conv2D(f_3x3, 3, padding='same', activation='relu')(b2)
    # b3 = layers.Conv2D(f_5x5_reduce, 1, padding='same', activation='relu')(x)
    # b3 = layers.Conv2D(f_5x5, 5, padding='same', activation='relu')(b3)
    # b4 = layers.MaxPooling2D(3, strides=1, padding='same')(x)
    # b4 = layers.Conv2D(f_pool_proj, 1, padding='same', activation='relu')(b4)
    # output = layers.concatenate([b1, b2, b3, b4], axis=-1)

    # --- YOUR CODE HERE ---
    pass

# ─────────────────────────────────────────────
# PART C: Compute the 10× reduction (the slide's headline result)
# Formula: compute = (output H × W) × (output channels) × (kernel size × kernel size × input channels)
# ─────────────────────────────────────────────

def compute_5x5_naive(H=28, W=28, C_in=192, N_out=32):
    """Compute cost of one 5×5 conv directly on full input."""
    return H * W * N_out * (5 * 5 * C_in)

def compute_5x5_with_reduction(H=28, W=28, C_in=192, C_reduce=16, N_out=32):
    """Compute cost of 1×1 reduce then 5×5 conv."""
    step1 = H * W * C_reduce * (1 * 1 * C_in)
    step2 = H * W * N_out * (5 * 5 * C_reduce)
    return step1 + step2, step1, step2

def compute_3x3_naive(H=28, W=28, C_in=192, N_out=128):
    return H * W * N_out * (3 * 3 * C_in)

def compute_3x3_with_reduction(H=28, W=28, C_in=192, C_reduce=96, N_out=128):
    step1 = H * W * C_reduce * (1 * 1 * C_in)
    step2 = H * W * N_out * (3 * 3 * C_reduce)
    return step1 + step2, step1, step2

# Compute and print the table
naive_5x5 = compute_5x5_naive()
real_5x5, r1_step1, r1_step2 = compute_5x5_with_reduction()
naive_3x3 = compute_3x3_naive()
real_3x3, r2_step1, r2_step2 = compute_3x3_with_reduction()

print("="*72)
print("COMPUTE REDUCTION TABLE — Naive vs Real Inception (input 28×28×192)")
print("="*72)
print(f"{'Branch':<22} | {'Naive':>15} | {'Real (with 1×1)':>18} | {'Reduction':>10}")
print("-"*72)
print(f"{'5×5 (32 filters)':<22} | {naive_5x5:>15,} | {real_5x5:>18,} | {naive_5x5/real_5x5:>9.2f}×")
print(f"{'  → 1×1 step (16)':<22} | {'—':>15} | {r1_step1:>18,} | {'':>10}")
print(f"{'  → 5×5 step (32)':<22} | {'—':>15} | {r1_step2:>18,} | {'':>10}")
print(f"{'3×3 (128 filters)':<22} | {naive_3x3:>15,} | {real_3x3:>18,} | {naive_3x3/real_3x3:>9.2f}×")
print("="*72)
print(f"\nSlide claim: ~10× reduction on 5×5 branch")
print(f"Actual:      {naive_5x5/real_5x5:.2f}× reduction on 5×5 branch")
print(f"             {naive_3x3/real_3x3:.2f}× reduction on 3×3 branch")

# ─────────────────────────────────────────────
# PART D: Shape verification on (28, 28, 192)
# ─────────────────────────────────────────────

print("\n" + "="*60)
print("SHAPE VERIFICATION")
print("="*60)

inp = tf.keras.Input(shape=(28, 28, 192))

naive_out = naive_inception(inp, f_1x1=64, f_3x3=128, f_5x5=32)
if naive_out is not None:
    # Naive output channels = 64 + 128 + 32 + 192 (maxpool preserves) = 416
    print(f"Naive Inception:  input={inp.shape[1:]}, output={naive_out.shape[1:]}")
    print(f"  Expected: (28, 28, 416)  {'✓' if naive_out.shape[1:] == (28,28,416) else '✗'}")
else:
    print("Naive Inception NOT IMPLEMENTED")

real_out = inception_module(inp, f_1x1=64, f_3x3_reduce=96, f_3x3=128,
                              f_5x5_reduce=16, f_5x5=32, f_pool_proj=32)
if real_out is not None:
    # Real output channels = 64 + 128 + 32 + 32 = 256 (Inception 3a config)
    print(f"Real Inception:   input={inp.shape[1:]}, output={real_out.shape[1:]}")
    print(f"  Expected: (28, 28, 256)  {'✓' if real_out.shape[1:] == (28,28,256) else '✗'}")
else:
    print("Real Inception NOT IMPLEMENTED")

# ─────────────────────────────────────────────
# PART E: Parameter counts comparison
# ─────────────────────────────────────────────

if naive_out is not None and real_out is not None:
    naive_model = models.Model(inp, naive_out)
    real_model  = models.Model(inp, real_out)

    print("\n" + "="*60)
    print("PARAMETER COMPARISON")
    print("="*60)
    print(f"Naive Inception module parameters: {naive_model.count_params():,}")
    print(f"Real Inception module parameters:  {real_model.count_params():,}")
    print(f"Parameter reduction:               {naive_model.count_params()/real_model.count_params():.2f}×")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Compute reduction table (must show ~10× for 5×5 branch)
# Shape verification (both modules produce correct output shapes)
# Parameter comparison (real should be much smaller than naive)
# ─────────────────────────────────────────────
