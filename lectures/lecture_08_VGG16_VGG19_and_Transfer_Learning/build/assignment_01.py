# Lecture 08 — Assignment 1: Reproduce — VGG16 from Scratch + Parameter Audit
# Task: Build VGG16 exactly, verify 138M params, train on driving scenes, show it fails.
# Prior concepts: Lecture 4 (param counting), Lecture 7 (architecture comparison)
# Required metric: full parameter table, val_accuracy (expected: poor), vs backbone_v1

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.layers import Rescaling
import time, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Synthetic 4-class driving dataset at 224×224
# (resize from 64×64 — VGG needs 224×224)
# ─────────────────────────────────────────────

def make_driving_scene(class_idx, n=1, size=224):
    """Synthetic driving images upscaled to 224×224."""
    imgs = []
    for _ in range(n):
        base = np.random.randint(50+class_idx*40, 100+class_idx*40, (size, size, 3), dtype=np.uint8)
        if class_idx == 0:  # day_highway: bright + lane marking
            base[size//2-4:size//2+4, :, :] = 210
        elif class_idx == 1:  # day_city: bright + blobs
            for _ in range(10):
                r, c = np.random.randint(0, size-20, 2)
                base[r:r+20, c:c+20, :] = np.random.randint(50, 255, 3, dtype=np.uint8)
        elif class_idx == 2:  # night: dark + headlight spots
            base = np.random.randint(5, 50, (size, size, 3), dtype=np.uint8)
            for _ in range(6):
                r, c = np.random.randint(20, size-20, 2)
                base[r:r+8, c:c+8, :] = np.random.randint(180, 255, (8, 8, 3), dtype=np.uint8)
        else:  # parking: grid lines
            for row in range(0, size, 40): base[row:row+3, :, :] = 200
            for col in range(0, size, 40): base[:, col:col+3, :] = 200
        imgs.append(base.astype(np.float32) / 255.0)
    return np.stack(imgs)

N = 100  # intentionally small to demonstrate the failure
X = np.concatenate([make_driving_scene(i, N) for i in range(4)])
y = np.concatenate([np.full(N, i, dtype=np.int32) for i in range(4)])
idx = np.random.permutation(len(X)); X, y = X[idx], y[idx]
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]
print(f"Dataset: {X.shape} — deliberately small to show from-scratch failure")

# ─────────────────────────────────────────────
# STEP 2: Build VGG16 from scratch
# ─────────────────────────────────────────────

def build_vgg16_scratch(input_shape=(224, 224, 3), num_classes=4):
    """
    VGG16 exact architecture. All padding='same', 3×3 kernels throughout.
    Architecture: 2-2-3-3-3 conv blocks + 3 FC layers.
    """
    # TODO: Build VGG16 using models.Sequential()
    # Block 1: 2× Conv2D(64, 3×3, relu, same) + MaxPool(2×2)
    # Block 2: 2× Conv2D(128, 3×3, relu, same) + MaxPool(2×2)
    # Block 3: 3× Conv2D(256, 3×3, relu, same) + MaxPool(2×2)
    # Block 4: 3× Conv2D(512, 3×3, relu, same) + MaxPool(2×2)
    # Block 5: 3× Conv2D(512, 3×3, relu, same) + MaxPool(2×2)
    # Flatten
    # Dense(4096, relu) → Dropout(0.5)
    # Dense(4096, relu) → Dropout(0.5)
    # Dense(num_classes, softmax)

    model = models.Sequential(name='VGG16-Scratch')

    # --- YOUR CODE HERE ---

    return model

vgg16 = build_vgg16_scratch()
vgg16.summary()

# ─────────────────────────────────────────────
# STEP 3: Parameter audit — fill in the table manually
# ─────────────────────────────────────────────

expected_params = {
    "Block1 Conv1_1 (64, C_in=3)":   None,  # TODO: 64×(9×3+1)
    "Block1 Conv1_2 (64, C_in=64)":  None,  # TODO: 64×(9×64+1)
    "Block2 Conv2_1 (128, C_in=64)": None,  # TODO: 128×(9×64+1)
    "Block2 Conv2_2 (128, C_in=128)":None,
    "Block3 Conv3_1 (256, C_in=128)":None,
    "Block3 Conv3_2 (256, C_in=256)":None,
    "Block3 Conv3_3 (256, C_in=256)":None,
    "Block4 Conv4_1 (512, C_in=256)":None,
    "Block4 Conv4_2 (512, C_in=512)":None,
    "Block4 Conv4_3 (512, C_in=512)":None,
    "Block5 Conv5_1 (512, C_in=512)":None,
    "Block5 Conv5_2 (512, C_in=512)":None,
    "Block5 Conv5_3 (512, C_in=512)":None,
    "FC6 Dense(4096, in=25088)":     None,  # TODO: (25088+1)×4096
    "FC7 Dense(4096, in=4096)":      None,  # TODO: (4096+1)×4096
    "FC8 Dense(4, in=4096)":         None,  # TODO: (4096+1)×4
}

print("\n--- Parameter Audit Table ---")
print(f"{'Layer':<40} | {'Expected':>10} | {'Verify'}")
print("-" * 65)
for name, val in expected_params.items():
    print(f"{name:<40} | {str(val):>10} | ← check model.summary()")
manual_total = sum(v for v in expected_params.values() if v is not None)
print(f"\nManual total: {manual_total:,}  |  model.summary() total: {vgg16.count_params():,}")
print(f"Target: ~138,357,544")

# ─────────────────────────────────────────────
# STEP 4: Train from scratch (expect poor results)
# ─────────────────────────────────────────────

vgg16.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

print("\n⚠ Training VGG16 from scratch on 320 images — expect overfitting!")
t0 = time.time()
history = vgg16.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=8,  # small batch — large model
    verbose=1
)
elapsed = time.time() - t0

scratch_val_acc = max(history.history['val_accuracy'])
scratch_train_acc = history.history['accuracy'][-1]
scratch_gap = scratch_train_acc - history.history['val_accuracy'][-1]

print(f"\nFrom-scratch results:")
print(f"  Train acc: {scratch_train_acc:.4f}")
print(f"  Best val:  {scratch_val_acc:.4f}")
print(f"  Overfitting gap: {scratch_gap:.4f}")
print(f"  Training time: {elapsed:.1f}s")

# ─────────────────────────────────────────────
# STEP 5: Compare with backbone_v1 (Lecture 5)
# ─────────────────────────────────────────────

# Load backbone_v1 val_accuracy from Lecture 5 (if available)
try:
    import sys; sys.path.insert(0, 'modules')
    from backbone_v1 import DrivingSceneClassifier
    v1 = DrivingSceneClassifier()
    # Rebuild and train quickly for comparison (or load saved checkpoint)
    v1.build_model()
    X_small = np.concatenate([make_driving_scene(i, N, size=64) for i in range(4)])
    y_small = np.concatenate([np.full(N, i, dtype=np.int32) for i in range(4)])
    idx_s = np.random.permutation(len(X_small))
    X_small, y_small = X_small[idx_s], y_small[idx_s]
    h_v1 = v1.train(X_small, y_small, epochs=15, validation_split=0.2)
    v1_val_acc = max(h_v1.history['val_accuracy'])
    v1_params = v1.model.count_params()
except Exception as e:
    print(f"backbone_v1 load failed: {e}")
    v1_val_acc = 0.0; v1_params = 0

print("\n" + "="*65)
print(f"{'Model':<20} | {'Params':>10} | {'Val Acc':>8} | {'Efficiency (acc/M)':>18}")
print("-"*65)
vgg_params = vgg16.count_params()
print(f"{'VGG16-Scratch':<20} | {vgg_params:>10,} | {scratch_val_acc:>8.4f} | {scratch_val_acc/(vgg_params/1e6):>18.4f}")
if v1_params > 0:
    print(f"{'backbone_v1':<20} | {v1_params:>10,} | {v1_val_acc:>8.4f} | {v1_val_acc/(v1_params/1e6):>18.4f}")
print("="*65)
print("\n→ LESSON: More parameters ≠ better accuracy when data is small.")
print("→ Transfer learning (Assignment 2) fixes this.")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Full parameter audit table (all values filled in)
# From-scratch val_accuracy (expected < backbone_v1)
# Efficiency comparison table
# One sentence: why did VGG16 from scratch fail here?
# ─────────────────────────────────────────────
