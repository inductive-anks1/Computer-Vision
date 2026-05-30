# Lecture 3 — Assignment 4: Receptive Field Analysis
# Type: Research & Design
# Prior lectures: Lecture 2 (convolution), Lecture 3 A1 (padded conv), NOTES_MASTER Section 6
#
# Deliverable: this file must run without errors and print the required table.

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))


# ─────────────────────────────────────────────────────────────────────────────
# Part A — Receptive field calculator
# ─────────────────────────────────────────────────────────────────────────────

def compute_receptive_field(layers: list) -> list:
    """
    Given a list of layer configs, return the effective receptive field
    size after each layer.

    Layer config format:
        {'type': 'conv', 'kernel': 3, 'stride': 1}
        {'type': 'pool', 'kernel': 2, 'stride': 2}

    Formula for effective receptive field (rf) growth:
        rf_0 = 1  (single pixel)
        For each layer n with kernel k_n and stride s_n:
            rf_n = rf_(n-1) + (k_n - 1) * jump
        where `jump` is the product of all strides in layers 0..n-1
        (how many input pixels each output pixel step corresponds to)

    Returns:
        list of rf sizes, one per layer, starting after layer 1
    """
    rf = 1          # initial receptive field = single pixel
    jump = 1        # cumulative stride product
    rf_per_layer = []

    for layer in layers:
        k = layer['kernel']
        s = layer['stride']
        rf = rf + (k - 1) * jump   # each new layer adds (k-1)*jump to the RF
        jump = jump * s             # update the jump for subsequent layers
        rf_per_layer.append(rf)

    return rf_per_layer


# ─────────────────────────────────────────────────────────────────────────────
# Part B — Four architectures
# ─────────────────────────────────────────────────────────────────────────────

architectures = {
    "Shallow_3x3": [
        {'type': 'conv', 'kernel': 3, 'stride': 1},
        {'type': 'conv', 'kernel': 3, 'stride': 1},
        {'type': 'pool', 'kernel': 2, 'stride': 2},
    ],
    "Deep_3x3": [
        {'type': 'conv', 'kernel': 3, 'stride': 1},
        {'type': 'conv', 'kernel': 3, 'stride': 1},
        {'type': 'conv', 'kernel': 3, 'stride': 1},
        {'type': 'pool', 'kernel': 2, 'stride': 2},
        {'type': 'conv', 'kernel': 3, 'stride': 1},
        {'type': 'conv', 'kernel': 3, 'stride': 1},
        {'type': 'pool', 'kernel': 2, 'stride': 2},
    ],
    "With_Stride2": [
        {'type': 'conv', 'kernel': 3, 'stride': 2},
        {'type': 'conv', 'kernel': 3, 'stride': 1},
        {'type': 'conv', 'kernel': 3, 'stride': 2},
    ],
    "Large_Kernel": [
        {'type': 'conv', 'kernel': 7, 'stride': 1},
        {'type': 'conv', 'kernel': 5, 'stride': 1},
        {'type': 'pool', 'kernel': 2, 'stride': 2},
    ],
}


def run_receptive_field_analysis():
    print("=== Part B: Receptive Field per Layer ===\n")

    # REQUIRED METRIC: final receptive field per architecture
    summary = {}

    for arch_name, layers in architectures.items():
        rfs = compute_receptive_field(layers)
        print(f"Architecture: {arch_name}")
        print(f"  {'Layer':>6}  {'Type':>6}  {'Kernel':>8}  {'Stride':>8}  {'RF after layer':>16}")
        for i, (layer, rf) in enumerate(zip(layers, rfs)):
            print(f"  {i+1:>6}  {layer['type']:>6}  {layer['kernel']:>8}  {layer['stride']:>8}  {rf:>16}")
        print()
        summary[arch_name] = rfs[-1] if rfs else 0

    print("\n=== REQUIRED METRIC: Final Receptive Field Summary ===")
    print(f"{'Architecture':<20} | {'Final RF':>10}")
    print('-' * 34)
    for arch_name, final_rf in summary.items():
        print(f"{arch_name:<20} | {final_rf:>10}")


# ─────────────────────────────────────────────────────────────────────────────
# Part C — Written analysis (fill this in)
# ─────────────────────────────────────────────────────────────────────────────

"""
WRITTEN ANALYSIS — complete after running the RF analysis above.

Q1: Which architecture reaches the largest receptive field with the fewest parameters?
    (Assume each conv layer has C=64 channels in and out.)
    Hint: count parameters for each architecture: per conv layer = k*k*C*C

    YOUR ANSWER:


Q2: Two stacked 3×3 conv layers have the same receptive field as one 5×5 layer.
    But how many parameters does each use? (C input channels, C output channels)
    - One 5×5 layer:         5×5×C×C = ?
    - Two 3×3 layers:        2×(3×3×C×C) = ?
    Which is more efficient?

    YOUR ANSWER:


Q3: A pedestrian in a 640×480 frame occupies roughly a 30×30 pixel region.
    You need the receptive field to be at least 30×30 to capture the whole pedestrian.
    Using only 3×3 conv layers with stride=1 and no pooling, how many layers do you need?
    (RF after N layers = 2N+1)
    Solve: 2N+1 >= 30  →  N >= ?
    Now add one 2×2 max pool after every 2 conv layers. How does this change the answer?

    YOUR ANSWER:

"""


if __name__ == '__main__':
    run_receptive_field_analysis()
