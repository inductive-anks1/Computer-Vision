# Lecture 4 — Assignment 2: Parameter Counting & CNN Architecture Design
# Type: Modify & Experiment
# Prior lectures: Lecture 3 (output size formula), this lecture's NOTES_MASTER Section 5
# Domain: designing compact vs accurate CNNs for self-driving car road scene classification
#
# Deliverable: runs without errors, prints all required metrics.

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))


# ─────────────────────────────────────────────────────────────────────────────
# Part A — Parameter counter from scratch
# ─────────────────────────────────────────────────────────────────────────────

def count_conv_params(kernel_size: int,
                      in_channels: int,
                      num_filters: int) -> dict:
    """
    Count parameters for one Conv2D layer.

    Formula:
        weights_per_filter = kernel_size * kernel_size * in_channels
        bias_per_filter    = 1
        total_per_filter   = weights_per_filter + bias_per_filter
        total_layer        = total_per_filter * num_filters

    Returns dict with all four values.
    """
    # YOUR CODE HERE
    weights_per_filter = None
    bias_per_filter = 1
    total_per_filter = None
    total_layer = None

    return {
        'weights_per_filter': weights_per_filter,
        'bias_per_filter':    bias_per_filter,
        'total_per_filter':   total_per_filter,
        'total_layer':        total_layer,
    }


def verify_against_keras():
    """
    Reproduce the class notebook's Keras architecture and verify every parameter count.
    Architecture: Conv2D(16, 3x3) → MaxPool → Conv2D(32, 3x3) → MaxPool on 100x100x3 input
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models

        model = models.Sequential([
            layers.Input(shape=(100, 100, 3)),
            layers.Conv2D(16, (3, 3), padding='same', strides=1, activation='relu'),
            layers.MaxPooling2D(pool_size=(2, 2), strides=2),
            layers.Conv2D(32, (3, 3), padding='same', strides=1, activation='relu'),
            layers.MaxPooling2D(pool_size=(2, 2), strides=2),
        ])

        print("=== Part A: Parameter Verification Against Keras ===\n")
        model.summary()
        print()

        # Manual calculation
        arch = [
            {'name': 'Conv2D(16,3x3) on RGB', 'k': 3, 'c_in': 3,  'n': 16},
            {'name': 'Conv2D(32,3x3) on 16ch', 'k': 3, 'c_in': 16, 'n': 32},
        ]

        print(f"{'Layer':<30} | {'Manual':>8} | {'Keras':>8} | {'Match?':>8}")
        print('-' * 62)

        keras_params = [
            layer.count_params()
            for layer in model.layers
            if 'conv' in layer.name
        ]

        for i, layer_cfg in enumerate(arch):
            result = count_conv_params(layer_cfg['k'], layer_cfg['c_in'], layer_cfg['n'])
            manual = result['total_layer'] if result['total_layer'] is not None else '?'
            keras  = keras_params[i] if i < len(keras_params) else '?'
            match  = '✓' if manual == keras else '✗'
            # REQUIRED METRIC
            print(f"{layer_cfg['name']:<30} | {str(manual):>8} | {str(keras):>8} | {match:>8}")

    except ImportError:
        print("TensorFlow not available. Manually compute and print the expected values:")
        print("Conv2D(16, 3x3) on RGB:    16 × (3×3×3 + 1) = 16 × 28 = 448")
        print("Conv2D(32, 3x3) on 16ch:   32 × (3×3×16 + 1) = 32 × 145 = 4640")


# ─────────────────────────────────────────────────────────────────────────────
# Part B — Design two CNNs for driving scene classification
# ─────────────────────────────────────────────────────────────────────────────

def print_manual_param_table(architecture: list, input_channels: int = 3):
    """
    Print parameter count table for a multi-layer architecture.
    architecture: list of (name, kernel_size, num_filters)
    """
    print(f"\n{'Layer':<28} | {'k':>4} | {'C_in':>6} | {'N':>6} | {'Manual':>10} | {'Notes'}")
    print('-' * 80)

    c_in = input_channels
    total = 0
    for name, k, n_filters in architecture:
        result = count_conv_params(k, c_in, n_filters)
        params = result['total_layer'] if result['total_layer'] is not None else '?'
        print(f"{name:<28} | {k:>4} | {c_in:>6} | {n_filters:>6} | {str(params):>10} | k×k×C_in+1={k*k*c_in+1}×{n_filters}")
        if result['total_layer'] is not None:
            total += result['total_layer']
        c_in = n_filters   # next layer's input depth = this layer's output depth

    print(f"{'TOTAL':<28} | {'':>4} | {'':>6} | {'':>6} | {total:>10}")
    return total


def design_compact_architecture():
    """
    Architecture A: compact CNN for embedded driving system.
    Input: 64x64x3 road scene patch. Budget: under 50,000 parameters.
    Classify: 0=clear_road, 1=pedestrian, 2=vehicle, 3=traffic_sign
    """
    # Design your architecture here — tune until total params < 50,000
    compact_arch = [
        # (layer_name, kernel_size, num_filters)
        ('Conv1 (RGB → 8 filters)',  3, 8),
        ('Conv2 (8 → 16 filters)',   3, 16),
        ('Conv3 (16 → 32 filters)',  3, 32),
    ]
    print("=== Architecture A: Compact (Embedded Car System) ===")
    print("Input: 64×64×3 road scene patch")
    total = print_manual_param_table(compact_arch)
    print(f"\nTarget: < 50,000 parameters. Status: {'OK' if total < 50000 else 'OVER BUDGET'}")
    return total


def design_accurate_architecture():
    """
    Architecture B: accurate CNN for server-side driving perception.
    Input: 224x224x3. No strict parameter limit.
    """
    accurate_arch = [
        ('Conv1 (RGB → 32 filters)',   3, 32),
        ('Conv2 (32 → 64 filters)',    3, 64),
        ('Conv3 (64 → 128 filters)',   3, 128),
        ('Conv4 (128 → 256 filters)',  3, 256),
        ('Conv5 (256 → 512 filters)',  3, 512),
    ]
    print("\n=== Architecture B: Accurate (Server-Side Perception) ===")
    print("Input: 224×224×3 road scene")
    total = print_manual_param_table(accurate_arch)
    print(f"\nTotal conv parameters: {total:,}")
    return total


# ─────────────────────────────────────────────────────────────────────────────
# Written analysis (complete in comment block)
# ─────────────────────────────────────────────────────────────────────────────

"""
WRITTEN ANALYSIS — complete after running the experiments above.

Q1: How does doubling the number of filters in Layer 1 affect Layer 2's parameter count?
    (Hint: C_in of Layer 2 = N_filters of Layer 1. Work through the numbers.)

    YOUR ANSWER:

Q2: In the compact architecture, which layer has the most parameters?
    What does this suggest about where to cut if you need to reduce further?

    YOUR ANSWER:

Q3: A self-driving car must run at 30 fps (33ms per frame). Fewer parameters = faster.
    But what is the risk of making the compact architecture TOO compact for road classification?

    YOUR ANSWER:

"""


if __name__ == '__main__':
    verify_against_keras()
    compact_total = design_compact_architecture()
    accurate_total = design_accurate_architecture()

    print(f"\n=== REQUIRED METRIC: Architecture Summary ===")
    print(f"Compact (A):  {compact_total:>10,} conv parameters")
    print(f"Accurate (B): {accurate_total:>10,} conv parameters")
    print(f"Ratio B/A: {accurate_total / max(compact_total, 1):.1f}×")
