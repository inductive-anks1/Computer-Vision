# Lecture 05 — Assignment 4: Research — Filter and Feature Map Visualization
# Task: Visualize what backbone_v1 learned. Analyze filter patterns and feature map activations.
# Requires backbone_v1.h5 from Assignment 3 to be trained and saved first.
# Required metric: 4 saved PNG files, shape printouts, 3 written observations.

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Load the trained backbone
# ─────────────────────────────────────────────

from modules.backbone_v1 import DrivingSceneClassifier

clf = DrivingSceneClassifier()
clf.load('checkpoints/backbone_v1.h5')
model = clf.model
print("Loaded backbone_v1 successfully")
print("Layers:")
for i, layer in enumerate(model.layers):
    print(f"  [{i}] {layer.name} — output: {layer.output_shape}")

# ─────────────────────────────────────────────
# STEP 2: Part A — Filter Visualization
# ─────────────────────────────────────────────

def visualize_filters(model, layer_index, n_filters=8, save_path=None):
    """
    Extract and visualize filters from the given conv layer.
    For a layer with input channels > 3, plot channel 0 only per filter.
    For the first layer (input channels = 3), plot all 3 channels per filter.
    """
    # Find the layer and get weights
    layer = model.layers[layer_index]
    if 'conv' not in layer.name:
        print(f"Layer {layer_index} ({layer.name}) is not a conv layer. Skipping.")
        return

    filters, biases = layer.get_weights()
    print(f"\nLayer {layer_index} ({layer.name}) filter shape: {filters.shape}")
    # filters.shape = (k, k, C_in, N_filters)

    # Normalize to [0, 1]
    f_min, f_max = filters.min(), filters.max()
    filters_norm = (filters - f_min) / (f_max - f_min + 1e-8)

    n_show = min(n_filters, filters.shape[3])
    C_in = filters.shape[2]

    if C_in == 3:
        # First conv layer: plot each filter's 3 channels
        fig, axes = plt.subplots(n_show, 3, figsize=(9, n_show * 2))
        for i in range(n_show):
            for c in range(3):
                ax = axes[i, c] if n_show > 1 else axes[c]
                ax.imshow(filters_norm[:, :, c, i], cmap='gray')
                ax.set_title(f'F{i} Ch{c}', fontsize=7)
                ax.axis('off')
        plt.suptitle(f'Layer {layer_index}: {layer.name} — RGB filters', fontsize=10)
    else:
        # Deeper layers: plot channel 0 of each filter
        cols = 4
        rows = (n_show + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
        axes = axes.flatten()
        for i in range(n_show):
            axes[i].imshow(filters_norm[:, :, 0, i], cmap='gray')
            axes[i].set_title(f'F{i}', fontsize=7)
            axes[i].axis('off')
        for i in range(n_show, len(axes)):
            axes[i].axis('off')
        plt.suptitle(f'Layer {layer_index}: {layer.name} — channel 0', fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.close()

# TODO: Call visualize_filters for the first conv layer (index 0) and second conv layer (index 2)
# visualize_filters(model, layer_index=0, n_filters=8, save_path='outputs/filters_layer0.png')
# visualize_filters(model, layer_index=2, n_filters=8, save_path='outputs/filters_layer2.png')


# ─────────────────────────────────────────────
# STEP 3: Part B — Feature Map Visualization
# ─────────────────────────────────────────────

def visualize_feature_maps(model, image_float32, layer_index, n_maps=8, save_path=None):
    """
    Build an intermediate model, run image through, plot the first n_maps feature maps.
    image_float32: shape (64, 64, 3), values in [0, 1]
    """
    # Build intermediate model outputting at layer_index
    intermediate_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=model.layers[layer_index].output
    )

    batch = np.expand_dims(image_float32, axis=0)  # (1, 64, 64, 3)
    features = intermediate_model.predict(batch, verbose=0)
    print(f"\nLayer {layer_index} ({model.layers[layer_index].name}) feature map shape: {features.shape}")

    # features.shape = (1, out_h, out_w, N_filters)
    n_show = min(n_maps, features.shape[-1])
    cols = 4
    rows = (n_show + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()
    for i in range(n_show):
        axes[i].imshow(features[0, :, :, i], cmap='viridis')
        axes[i].set_title(f'Map {i}', fontsize=7)
        axes[i].axis('off')
    for i in range(n_show, len(axes)):
        axes[i].axis('off')
    plt.suptitle(f'Layer {layer_index}: {model.layers[layer_index].name} — feature maps', fontsize=10)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        print(f"Saved: {save_path}")
    plt.close()

# Create a synthetic night scene test image
night_img = np.random.randint(5, 50, (64, 64, 3), dtype=np.uint8)
for _ in range(4):
    r, c = np.random.randint(10, 55, 2)
    night_img[r:r+3, c:c+3, :] = np.random.randint(180, 255, (3, 3, 3), dtype=np.uint8)
night_float = night_img.astype(np.float32) / 255.0

# TODO: Call visualize_feature_maps for layer indices 0, 2, and 4 (first 3 conv layers)
# Use the night scene image
# visualize_feature_maps(model, night_float, layer_index=0, n_maps=8, save_path='outputs/feature_maps_layer0.png')
# visualize_feature_maps(model, night_float, layer_index=2, n_maps=8, save_path='outputs/feature_maps_layer2.png')
# visualize_feature_maps(model, night_float, layer_index=4, n_maps=8, save_path='outputs/feature_maps_layer4.png')


# ─────────────────────────────────────────────
# STEP 4: Part C — Written Analysis (fill in the comments)
# Run Parts A and B first, then come back and write your observations.
# ─────────────────────────────────────────────

# Q1: What patterns do the first-layer filters detect?
# (Look at the filter images from layer 0. Do they look like edge detectors? Colour patches?)
# A1: TODO

# Q2: How do the feature maps change from layer 0 to layer 4?
# (Are they smaller? More abstract? Sparser or denser?)
# A2: TODO

# Q3: If you were designing a self-driving car backbone, which feature maps would you want?
# (Think about what information is critical: edges of road markings? Colour of traffic lights?)
# A3: TODO

# ─────────────────────────────────────────────
# VERIFICATION: Check all 4 output files exist
# ─────────────────────────────────────────────

expected_outputs = [
    'outputs/filters_layer0.png',
    'outputs/filters_layer2.png',
    'outputs/feature_maps_layer0.png',
    'outputs/feature_maps_layer2.png',
    'outputs/feature_maps_layer4.png',
]

print("\n--- Output File Check ---")
for path in expected_outputs:
    status = "EXISTS" if os.path.exists(path) else "MISSING"
    print(f"  {status}: {path}")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# List of saved PNG files (must all exist)
# One observation per layer (what you saw)
# ─────────────────────────────────────────────
