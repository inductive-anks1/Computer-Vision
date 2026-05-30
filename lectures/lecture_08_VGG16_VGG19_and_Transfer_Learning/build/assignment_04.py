# Lecture 08 — Assignment 4: Research — VGGNet Paper + Fine-tuning Depth Ablation
# Task: Read VGGNet paper. Ablate freeze depth (FE / FT-B5 / FT-B45 / FT-ALL). Build architecture table.
# Prior concepts: Lectures 3(RF), 7(architecture table), 8(TL strategies)
# Required metric: ablation table, 3×3 vs 5×5 parameter math, written analysis

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models
from tensorflow.keras.layers import Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import time, os

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# PART A: Read VGGNet Paper FIRST
# URL: https://arxiv.org/abs/1409.1556
# READ before writing any code:
#   - Section 2 (Table 1 — all 6 configurations: A, A-LRN, B, C, D, E)
#   - Section 2.1 (the 3×3 kernel argument — copy the math)
#   - Section 4.1 (Table 3 — single-test-scale results for VGG-D and VGG-E)
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# PART B: Fine-Tuning Depth Ablation
# ─────────────────────────────────────────────

def make_scene(class_idx, n=80, size=224):
    imgs = []
    for _ in range(n):
        base = np.random.randint(50+class_idx*40, 100+class_idx*40, (size,size,3), dtype=np.uint8)
        if class_idx == 0: base[size//2-4:size//2+4,:,:]=210
        elif class_idx == 1:
            for _ in range(10):
                r,c=np.random.randint(0,size-20,2); base[r:r+20,c:c+20,:]=np.random.randint(50,255,3,dtype=np.uint8)
        elif class_idx == 2:
            base=np.random.randint(5,50,(size,size,3),dtype=np.uint8)
            for _ in range(6):
                r,c=np.random.randint(20,size-20,2); base[r:r+8,c:c+8,:]=np.random.randint(180,255,(8,8,3),dtype=np.uint8)
        else:
            for row in range(0,size,40): base[row:row+3,:,:]=200
            for col in range(0,size,40): base[:,col:col+3,:]=200
        imgs.append(base.astype(np.float32)/255.0)
    return np.stack(imgs)

N = 60
X = np.concatenate([make_scene(i, N) for i in range(4)])
y = np.concatenate([np.full(N, i, dtype=np.int32) for i in range(4)])
idx = np.random.permutation(len(X)); X, y = X[idx], y[idx]
split = int(0.8 * len(X))
X_tr, X_val = X[:split], X[split:]
y_tr, y_val = y[:split], y[split:]

callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-7),
]

def build_tl_model(freeze_until, fine_tune_lr=1e-5):
    """
    Build VGG16 TL model with specified freeze boundary.
    freeze_until: int — freeze layers[:freeze_until], unfreeze layers[freeze_until:]
                  19 = all frozen (feature extraction)
    """
    base = VGG16(weights='imagenet', include_top=False, input_tensor=Input(shape=(224,224,3)))
    base.trainable = True
    for layer in base.layers[:freeze_until]:
        layer.trainable = False
    for layer in base.layers[freeze_until:]:
        layer.trainable = True

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(4, activation='softmax'),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
        loss='sparse_categorical_crossentropy', metrics=['accuracy']
    )
    return model

# VGG16 block boundaries (layer indices):
# Block 1: layers 1-3   (conv1_1, conv1_2, pool1)
# Block 2: layers 4-6   (conv2_1, conv2_2, pool2)
# Block 3: layers 7-10  (conv3_1, conv3_2, conv3_3, pool3)
# Block 4: layers 11-14 (conv4_1, conv4_2, conv4_3, pool4)
# Block 5: layers 15-18 (conv5_1, conv5_2, conv5_3, pool5)
# Total: 19 layers in base model

configs = [
    ("FE (all frozen)",    19, 1e-4),  # freeze all 19 layers
    ("FT-B5 (Block5 free)", 15, 1e-5), # freeze blocks 1-4, unfreeze block 5
    ("FT-B45 (B4+5 free)", 11, 1e-5), # freeze blocks 1-3, unfreeze blocks 4-5
    ("FT-ALL (none frozen)", 0, 1e-5), # unfreeze everything
]

ablation_results = []

for config_name, freeze_until, lr in configs:
    print(f"\n{'='*50}\n{config_name}\n{'='*50}")
    model = build_tl_model(freeze_until, lr)

    trainable = sum(np.prod(v.shape) for v in model.trainable_variables)
    total = model.count_params()
    print(f"Trainable: {trainable:,} / {total:,}")

    t0 = time.time()
    h = model.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                  epochs=15, batch_size=8, callbacks=callbacks, verbose=0)
    elapsed = time.time() - t0

    train_acc = h.history['accuracy'][-1]
    val_acc = max(h.history['val_accuracy'])
    gap = train_acc - h.history['val_accuracy'][-1]

    ablation_results.append(dict(
        name=config_name, trainable=trainable, time_s=elapsed,
        val_acc=val_acc, train_acc=train_acc, gap=gap
    ))
    print(f"Val acc={val_acc:.4f}, Gap={gap:.4f}")

# ─────────────────────────────────────────────
# Print ablation table
# ─────────────────────────────────────────────

print("\n" + "="*85)
print(f"{'Config':<25}|{'Trainable':>12}|{'Time':>8}|{'Val Acc':>8}|{'Train Acc':>10}|{'Gap':>7}")
print("-"*85)
for r in ablation_results:
    print(f"{r['name']:<25}|{r['trainable']:>12,}|{r['time_s']:>7.1f}s|"
          f"{r['val_acc']:>8.4f}|{r['train_acc']:>10.4f}|{r['gap']:>7.4f}")
print("="*85)

# ─────────────────────────────────────────────
# PART C: Written Analysis
# ─────────────────────────────────────────────

print("\n\n--- PART C: Written Analysis ---")
print("(Fill in the TODO answers below as comments)")

# C1: Parameter math — 2×(3×3) vs 1×(5×5)
# From VGGNet paper Section 2.1:
# A single 5×5 filter on C input channels: _____ parameters
# Two 3×3 filters on C input channels:    _____ parameters
# % reduction: _____

print("\nC1: 3×3 vs 5×5 parameter math:")
C = 256  # example channel count
single_5x5 = 5*5*C*C  # one 5×5 filter
two_3x3 = 2*(3*3*C*C)  # two 3×3 filters
print(f"  One 5×5 (C={C}): {single_5x5:,} weights")
print(f"  Two 3×3 (C={C}): {two_3x3:,} weights")
print(f"  Reduction:       {100*(single_5x5-two_3x3)/single_5x5:.1f}%")
# TODO: Repeat this for three 3×3 vs one 7×7

# C2: Does more unfreezing always help?
# A2: TODO — look at your ablation table FT-ALL row. Does it have the highest val_acc?
#     If not, why? (hint: catastrophic forgetting + small dataset)

# C3: Which VGG block is most transferable to self-driving?
# From Yosinski et al. (2014): early layers (Block 1-2) learn general edge detectors.
# Later layers (Block 4-5) learn ImageNet-specific features (dog fur, car shapes).
# A3: TODO — which blocks would you keep frozen for a self-driving car domain?

# C4: Yellow road markings
# Country uses yellow lane markings instead of white.
# Would you fine-tune Block 1 (edge detectors) or Block 5 (semantic features)?
# A4: TODO — Block 1 detects edges regardless of colour. Block 5 might encode "white = lane".
#     Think about what each block is actually detecting before answering.

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Full ablation table
# C1 math (3×3 vs 5×5 vs 7×7 parameter comparison)
# Answers to C2-C4 (1-2 sentences each)
# ─────────────────────────────────────────────
