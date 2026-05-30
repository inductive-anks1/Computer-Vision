# Lecture 4 — Assignment 4: CNN Explainer + Keras Architecture for Driving Classification
# Type: Research & Design
# Prior lectures: Lectures 1–4 (all concepts)
# Domain: build and analyze a CNN for road scene patch classification
#
# Deliverable: runs without errors, prints model summary and parameter table.

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))


# ─────────────────────────────────────────────────────────────────────────────
# Part A — CNN Explainer Investigation (written in comment block at bottom)
# Open: https://poloclub.github.io/cnn-explainer
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# Part B — Build a 3-layer Keras CNN for road scene patch classification
# ─────────────────────────────────────────────────────────────────────────────

def build_driving_cnn(input_shape=(64, 64, 3), num_classes=4):
    """
    3-layer CNN for classifying 64×64×3 road scene patches.
    Classes: 0=clear_road, 1=pedestrian, 2=vehicle, 3=traffic_sign

    Architecture:
    - Conv1: 16 filters, 3x3, same padding, ReLU  ← learns colour edges
    - MaxPool 2x2
    - Conv2: 32 filters, 3x3, same padding, ReLU  ← learns shapes from colour
    - MaxPool 2x2
    - Conv3: 64 filters, 3x3, same padding, ReLU  ← learns object patterns
    - Global Average Pooling                        ← compact feature vector (no parameters)
    - Dense(num_classes, softmax)                  ← road scene classification

    Fill in the TODO sections.
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models

        model = models.Sequential()
        model.add(layers.Input(shape=input_shape))

        # TODO: Layer 1 — Conv2D(16, (3,3), padding='same', activation='relu')
        # YOUR CODE

        # TODO: MaxPooling2D
        # YOUR CODE

        # TODO: Layer 2 — Conv2D(32, (3,3), padding='same', activation='relu')
        # YOUR CODE

        # TODO: MaxPooling2D
        # YOUR CODE

        # TODO: Layer 3 — Conv2D(64, (3,3), padding='same', activation='relu')
        # YOUR CODE

        # TODO: Global Average Pooling (layers.GlobalAveragePooling2D())
        # YOUR CODE

        # TODO: Dense(num_classes, activation='softmax')
        # YOUR CODE

        return model

    except ImportError:
        print("TensorFlow not available. Implement using PyTorch or sketch the architecture manually.")
        return None


def print_param_analysis(model, input_channels=3):
    """Print manual parameter count vs Keras and compare GAP vs Flatten."""
    if model is None:
        return

    print("\n=== REQUIRED METRIC: Model Summary ===")
    model.summary()

    # Manual parameter table
    arch = [
        ('Conv1 (16 filters, 3x3, RGB)',    3, 3,  16),
        ('Conv2 (32 filters, 3x3, 16ch)',   3, 16, 32),
        ('Conv3 (64 filters, 3x3, 32ch)',   3, 32, 64),
    ]

    print(f"\n{'Layer':<30} | {'k':>4} | {'C_in':>6} | {'N':>6} | {'Params':>10}")
    print('-' * 65)
    total = 0
    for name, k, c_in, n in arch:
        params = n * (k * k * c_in + 1)
        print(f"{name:<30} | {k:>4} | {c_in:>6} | {n:>6} | {params:>10,}")
        total += params
    print(f"{'Total conv params':<30} | {'':>4} | {'':>6} | {'':>6} | {total:>10,}")

    # GAP vs Flatten comparison
    # After Conv3 with same padding on 64x64 input:
    # After 2x MaxPool(2x2): 64/2/2 = 16 → feature map is 16×16×64
    gap_output = 64          # one value per filter in last conv layer
    flatten_output = 16 * 16 * 64  # 16384

    gap_dense_params    = gap_output * num_classes + num_classes
    flatten_dense_params = flatten_output * num_classes + num_classes
    num_classes = 4

    print(f"\n=== REQUIRED METRIC: GAP vs Flatten Comparison ===")
    print(f"GAP output size:     {gap_output}")
    print(f"Flatten output size: {flatten_output}")
    print(f"Dense params with GAP:     {gap_dense_params:,}    (GAP_size × num_classes + bias)")
    print(f"Dense params with Flatten: {flatten_dense_params:,}   (Flatten_size × num_classes + bias)")
    print(f"Parameter savings from GAP: {flatten_dense_params - gap_dense_params:,} fewer parameters")


num_classes = 4

if __name__ == '__main__':
    model = build_driving_cnn(input_shape=(64, 64, 3), num_classes=num_classes)
    print_param_analysis(model)


# ─────────────────────────────────────────────────────────────────────────────
# Part A — CNN Explainer written analysis (fill in after visiting the tool)
# ─────────────────────────────────────────────────────────────────────────────

"""
CNN EXPLAINER INVESTIGATION
Open: https://poloclub.github.io/cnn-explainer

Answer all three questions after using the tool interactively.

Q1: What do the first-layer kernels look like?
    Describe 3 of the visible kernels. Do any resemble the Sobel, Laplacian,
    or Gaussian kernels you built by hand in Lectures 2–3?

    YOUR ANSWER:

Q2: In the 2nd or 3rd convolutional layer, do the feature maps look more
    abstract and harder to visually interpret?
    What does this tell you about how deep representations differ from shallow ones?

    YOUR ANSWER:

Q3: Which class probability is highest for your test image?
    Looking at the flattened feature vector (the bar chart before softmax),
    does the distribution of activations seem reasonable for that prediction?

    YOUR ANSWER:

Q4 (bonus): After looking at CNN Explainer, can you explain in one sentence
    why the first-layer filters of a CNN trained on ImageNet look similar to
    the Sobel and Gaussian kernels you hand-designed? Connect this to
    Lecture 1 (Hubel & Wiesel) and Lecture 2 (kernels as feature detectors).

    YOUR ANSWER:

"""
