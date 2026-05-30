# Lecture 09 — Assignment 2: Experiment — Reproduce the Degradation Proof
# Task: Show plain-20 is WORSE than plain-8 (degradation). Show ResNet-20 >= ResNet-8 (fixed).
# This reproduces Figure 1 from the ResNet paper using adverse driving conditions as the task.
# Prior: Lectures 5-6 (training pipeline, augmentation), Lecture 8 (VGG depth showed same issue)
# Self-driving use case: Adverse condition classification (rain/fog/night/clear)

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import time, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Synthetic adverse condition dataset
# Classes: clear / rain / fog / night
# Use modules/augmentation.py from Lecture 6 for rain and fog
# ─────────────────────────────────────────────

def make_clear(n=100, size=64):
    imgs = np.random.randint(140, 200, (n, size, size, 3), dtype=np.uint8)
    for i in range(n): imgs[i, size//2-3:size//2+3, :, :] = 220
    return imgs.astype(np.float32)/255.0

def make_rain(n=100, size=64):
    imgs = np.random.randint(60, 120, (n, size, size, 3), dtype=np.uint8)
    for i in range(n):
        for _ in range(25):
            x = np.random.randint(0, size)
            y0, y1 = np.random.randint(0, size//2), np.random.randint(size//2, size)
            imgs[i, y0:y1, x, :] = np.random.randint(160, 210, 3, dtype=np.uint8)
    return imgs.astype(np.float32)/255.0

def make_fog(n=100, size=64):
    base = np.random.randint(100, 160, (n, size, size, 3), dtype=np.uint8)
    fog = np.full_like(base, 230, dtype=np.uint8)
    imgs = (base.astype(np.float32)*0.4 + fog.astype(np.float32)*0.6)
    return np.clip(imgs, 0, 255).astype(np.float32)/255.0

def make_night(n=100, size=64):
    imgs = np.random.randint(5, 40, (n, size, size, 3), dtype=np.uint8)
    for i in range(n):
        for _ in range(5):
            r, c = np.random.randint(10, size-10, 2)
            imgs[i, r:r+5, c:c+5, :] = np.random.randint(180, 255, (5, 5, 3), dtype=np.uint8)
    return imgs.astype(np.float32)/255.0

N = 100
X = np.concatenate([make_clear(N), make_rain(N), make_fog(N), make_night(N)])
y = np.concatenate([np.full(N,i,dtype=np.int32) for i in range(4)])
idx = np.random.permutation(len(X)); X, y = X[idx], y[idx]
sp = int(0.8*len(X)); X_tr, X_val = X[:sp], X[sp:]; y_tr, y_val = y[:sp], y[sp:]
print(f"Adverse condition dataset: {X.shape}")

callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6),
]

# ─────────────────────────────────────────────
# STEP 2: Build plain networks (no skip connections)
# ─────────────────────────────────────────────

def build_plain_network(depth, input_shape=(64,64,3), n_classes=4):
    """
    Plain network: stack of Conv+BN+ReLU layers. NO skip connections.
    Depth controls number of conv layers.
    Each layer: Conv2D(64, 3×3, same) → BN → ReLU
    """
    # TODO: Build a sequential model with `depth` conv layers
    # After all conv layers: GlobalAveragePooling2D → Dense(n_classes, softmax)
    # Use same filter count (64) throughout for fair comparison

    inputs = tf.keras.Input(shape=input_shape)
    x = inputs

    # TODO: Add `depth` layers of Conv2D(64, 3×3, same) → BN → ReLU
    # for _ in range(depth):
    #     x = layers.Conv2D(64, 3, padding='same', use_bias=False)(x)
    #     x = layers.BatchNormalization()(x)
    #     x = layers.Activation('relu')(x)

    # --- YOUR CODE HERE ---

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(n_classes, activation='softmax')(x)
    return models.Model(inputs, x, name=f'Plain-{depth}')

# ─────────────────────────────────────────────
# STEP 3: Build ResNet-style networks (with skip connections)
# ─────────────────────────────────────────────

def basic_block_fn(x, filters=64, stride=1):
    shortcut = x
    x = layers.Conv2D(filters,3,strides=stride,padding='same',use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters,3,strides=1,padding='same',use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters,1,strides=stride,use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    return x

def build_resnet(n_blocks, input_shape=(64,64,3), n_classes=4):
    """
    ResNet with n_blocks pairs of basic blocks.
    Total trainable layers = n_blocks × 2 + 2 (initial + head).
    """
    inputs = tf.keras.Input(shape=input_shape)
    x = inputs

    # Initial conv
    x = layers.Conv2D(64, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    # Residual blocks
    # TODO: Add n_blocks basic blocks with skip connections
    # for _ in range(n_blocks):
    #     x = basic_block_fn(x, filters=64, stride=1)

    # --- YOUR CODE HERE ---

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(n_classes, activation='softmax')(x)
    return models.Model(inputs, x, name=f'ResNet-{n_blocks*2+2}')

# ─────────────────────────────────────────────
# STEP 4: Train all 4 architectures and collect results
# ─────────────────────────────────────────────

configs = [
    ("Plain-8",   build_plain_network, 8,  False),
    ("Plain-20",  build_plain_network, 20, False),
    ("ResNet-8",  build_resnet,        4,  True),   # 4 blocks × 2 = 8 residual layers + 2
    ("ResNet-20", build_resnet,        9,  True),   # 9 blocks × 2 = 18 residual layers + 2
]

results = []
EPOCHS = 20

for name, builder, depth_or_blocks, is_resnet in configs:
    print(f"\n{'='*45}\nTraining: {name}\n{'='*45}")
    model = builder(depth_or_blocks)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    n_params = model.count_params()

    t0 = time.time()
    h = model.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                  epochs=EPOCHS, batch_size=32, callbacks=callbacks, verbose=0)
    elapsed = time.time() - t0

    train_acc = h.history['accuracy'][-1]
    val_acc   = max(h.history['val_accuracy'])
    gap       = train_acc - h.history['val_accuracy'][-1]
    epochs_run = len(h.history['accuracy'])

    results.append(dict(name=name, params=n_params, time_s=elapsed,
                         train_acc=train_acc, val_acc=val_acc, gap=gap, epochs=epochs_run))
    print(f"  Params={n_params:,} | Train={train_acc:.4f} | Val={val_acc:.4f}")

# ─────────────────────────────────────────────
# STEP 5: Print degradation proof table
# ─────────────────────────────────────────────

print("\n" + "="*85)
print(f"{'Architecture':<15}|{'Params':>8}|{'TrainAcc':>10}|{'ValAcc':>8}|{'Gap':>7}|{'Degraded?':>10}")
print("-"*85)

plain8_train = results[0]['train_acc']
resnet8_train = results[2]['train_acc']

for r in results:
    # Degradation: is this deeper model WORSE than the shallower baseline of same type?
    if 'Plain-20' in r['name']:
        degraded = "YES" if r['train_acc'] < plain8_train else "No"
    elif 'ResNet-20' in r['name']:
        degraded = "No" if r['train_acc'] >= resnet8_train else "???"
    else:
        degraded = "Baseline"
    print(f"{r['name']:<15}|{r['params']:>8,}|{r['train_acc']:>10.4f}|{r['val_acc']:>8.4f}|{r['gap']:>7.4f}|{degraded:>10}")
print("="*85)

# ─────────────────────────────────────────────
# STEP 6: Plot training curves (reproduce Figure 1 style)
# ─────────────────────────────────────────────

import matplotlib.pyplot as plt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.set_title('Plain Networks — Degradation Problem')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Training Accuracy')
ax2.set_title('ResNets — No Degradation')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Validation Accuracy')

colors = {'Plain-8': 'blue', 'Plain-20': 'red', 'ResNet-8': 'blue', 'ResNet-20': 'red'}
for r in results:
    # Re-run to get history objects — or just use the val_acc values
    pass  # Optional: plot full curves if you save history objects

plt.tight_layout()
plt.savefig('outputs/degradation_proof.png')
print("Saved: outputs/degradation_proof.png")

# ─────────────────────────────────────────────
# STEP 7: Answer in comments
# ─────────────────────────────────────────────

# Q1: Did Plain-20 have WORSE training accuracy than Plain-8?
# A1: TODO

# Q2: Did ResNet-20 have better or equal accuracy vs ResNet-8?
# A2: TODO

# Q3: This reproduces Figure 1 from the ResNet paper.
#     Does your experiment support the degradation claim?
# A3: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Full degradation proof table
# "Plain-20 train_acc = X.XX vs Plain-8 train_acc = X.XX — degradation = YES/NO"
# "ResNet-20 val_acc = X.XX vs ResNet-8 val_acc = X.XX — degradation fixed = YES/NO"
# ─────────────────────────────────────────────
