# Lecture 09 — Assignment 1: Reproduce — Implement Both Residual Block Types from Scratch
# Task: Build BasicBlock (ResNet-18 style) and BottleneckBlock (ResNet-50 style) from scratch.
# Verify skip connection shape math. Build mini ResNet for traffic sign digit classification.
# Prior: Lecture 4 (param counting), Lecture 7 (LeNet sign task), Lecture 8 (BN before ReLU)
# Required metric: shape verification table + val_accuracy vs LeNet-5

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import os

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# PART A: Basic Block (ResNet-18/34 style)
# Two 3×3 conv layers + skip connection
# ─────────────────────────────────────────────

def basic_block(x, filters, stride=1, name_prefix=''):
    """
    ResNet-18/34 basic residual block.
    Two 3×3 convolutions with BatchNorm. Skip = identity or 1×1 projection.
    use_bias=False because BatchNorm handles the bias (Lecture 8 principle).
    """
    shortcut = x

    # TODO: First conv
    # x = layers.Conv2D(filters, 3, strides=stride, padding='same',
    #                   use_bias=False, name=f'{name_prefix}conv1')(x)
    # x = layers.BatchNormalization(name=f'{name_prefix}bn1')(x)
    # x = layers.Activation('relu', name=f'{name_prefix}relu1')(x)

    # TODO: Second conv (stride=1, padding=same)
    # x = layers.Conv2D(filters, 3, strides=1, padding='same',
    #                   use_bias=False, name=f'{name_prefix}conv2')(x)
    # x = layers.BatchNormalization(name=f'{name_prefix}bn2')(x)

    # TODO: Projection shortcut if dimensions change
    # if stride != 1 or shortcut.shape[-1] != filters:
    #     shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False,
    #                              name=f'{name_prefix}shortcut_conv')(shortcut)
    #     shortcut = layers.BatchNormalization(name=f'{name_prefix}shortcut_bn')(shortcut)

    # TODO: Add and final ReLU
    # x = layers.Add(name=f'{name_prefix}add')([x, shortcut])
    # x = layers.Activation('relu', name=f'{name_prefix}relu2')(x)

    # --- YOUR CODE HERE ---
    pass  # remove this when implemented
    return x

# ─────────────────────────────────────────────
# PART B: Bottleneck Block (ResNet-50 style)
# 1×1 (reduce) → 3×3 (process) → 1×1×4 (expand) + skip
# ─────────────────────────────────────────────

def bottleneck_block(x, filters, stride=1, name_prefix=''):
    """
    ResNet-50 bottleneck block.
    filters: bottleneck width (output channels = filters×4)
    """
    shortcut = x

    # TODO: 1×1 reduce (filters, not filters*4)
    # x = layers.Conv2D(filters, 1, strides=stride, padding='same', use_bias=False)(x)
    # x = layers.BatchNormalization()(x)
    # x = layers.Activation('relu')(x)

    # TODO: 3×3 process (stride=1, same padding)
    # x = layers.Conv2D(filters, 3, strides=1, padding='same', use_bias=False)(x)
    # x = layers.BatchNormalization()(x)
    # x = layers.Activation('relu')(x)

    # TODO: 1×1 expand (filters*4)
    # x = layers.Conv2D(filters * 4, 1, strides=1, padding='same', use_bias=False)(x)
    # x = layers.BatchNormalization()(x)

    # TODO: Projection shortcut if stride != 1 OR channel count doesn't match filters*4
    # if stride != 1 or shortcut.shape[-1] != filters * 4:
    #     shortcut = layers.Conv2D(filters*4, 1, strides=stride, use_bias=False)(shortcut)
    #     shortcut = layers.BatchNormalization()(shortcut)

    # TODO: Add and final ReLU
    # x = layers.Add()([x, shortcut])
    # x = layers.Activation('relu')(x)

    # --- YOUR CODE HERE ---
    pass
    return x

# ─────────────────────────────────────────────
# PART C: Verify shapes
# ─────────────────────────────────────────────

def verify_block_shapes():
    """
    Test both block types with identity and projection shortcuts.
    Print shape verification table.
    """
    print("="*65)
    print("SHAPE VERIFICATION TABLE")
    print("="*65)
    print(f"{'Test':<30} | {'Input':>12} | {'Output':>12} | {'Pass?'}")
    print("-"*65)

    tests = [
        # (block_type, input_shape, filters, stride, expected_output)
        ("BasicBlock identity",     (14, 14, 64),  64,  1, (14, 14, 64)),
        ("BasicBlock projection",   (28, 28, 64),  128, 2, (14, 14, 128)),
        ("BottleneckBlock identity",(14, 14, 256), 64,  1, (14, 14, 256)),
        ("BottleneckBlock project", (28, 28, 128), 128, 2, (14, 14, 512)),
    ]

    for name, in_shape, filters, stride, expected in tests:
        inp = tf.keras.Input(shape=in_shape)
        if "Basic" in name:
            out = basic_block(inp, filters, stride)
        else:
            out = bottleneck_block(inp, filters, stride)

        if out is not None:
            actual = tuple(out.shape[1:])
            passed = "✓" if actual == expected else "✗"
            print(f"{name:<30} | {str(in_shape):>12} | {str(actual):>12} | {passed} (expected {expected})")
        else:
            print(f"{name:<30} | {str(in_shape):>12} | {'NOT IMPL':>12} | ✗")

    print("="*65)

verify_block_shapes()

# ─────────────────────────────────────────────
# PART D: Mini ResNet-18 for speed limit sign classification
# 4 classes: 30/50/60/80 km/h, input (32, 32, 1)
# ─────────────────────────────────────────────

def build_mini_resnet18(input_shape=(32, 32, 1), n_classes=4):
    """
    Small ResNet-18-style network for sign digit recognition.
    Uses basic_block. No large initial 7×7 conv (input is too small).
    """
    inputs = tf.keras.Input(shape=input_shape)

    # Initial conv (3×3, not 7×7 — input is only 32×32)
    # TODO: Conv2D(32, 3, padding='same', use_bias=False) → BN → ReLU
    x = inputs  # replace this with your initial conv

    # Stage 1: basic_block(32, stride=1) × 2
    # TODO: 2 basic blocks

    # Stage 2: basic_block(64, stride=2) + basic_block(64, stride=1)
    # TODO: downsample then same-dim block

    # Output head
    # TODO: GlobalAveragePooling2D → Dense(n_classes, softmax)

    # --- YOUR CODE HERE ---
    outputs = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(n_classes, activation='softmax')(outputs)

    model = models.Model(inputs, outputs, name='MiniResNet18-Signs')
    return model

# Synthetic sign data (same as Lecture 7 Assignment 1)
def make_sign(class_idx, n=200):
    imgs = []
    for _ in range(n):
        img = np.random.randint(class_idx*40+30, class_idx*40+80, (32, 32), dtype=np.uint8)
        if class_idx == 0: img[8:24, 14:22] = np.random.randint(180,255,(16,8),dtype=np.uint8)
        elif class_idx == 1: img[6:10, 8:24] = np.random.randint(180,255,(4,16),dtype=np.uint8)
        elif class_idx == 2:
            for r in range(32):
                for c in range(32):
                    if (r-18)**2+(c-16)**2 < 64: img[r,c]=np.random.randint(180,255)
        else:
            for r in range(32):
                for c in range(32):
                    if (r-10)**2+(c-16)**2<36 or (r-22)**2+(c-16)**2<36: img[r,c]=np.random.randint(180,255)
        imgs.append(img.astype(np.float32)/255.0)
    return np.stack(imgs)[..., np.newaxis]  # (N, 32, 32, 1)

X = np.concatenate([make_sign(i) for i in range(4)])
y = np.concatenate([np.full(200, i, dtype=np.int32) for i in range(4)])
idx = np.random.permutation(len(X)); X, y = X[idx], y[idx]
sp = int(0.8*len(X))
X_tr, X_val = X[:sp], X[sp:]; y_tr, y_val = y[:sp], y[sp:]

resnet_sign = build_mini_resnet18()
resnet_sign.summary()
resnet_sign.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

from tensorflow.keras.callbacks import EarlyStopping
h = resnet_sign.fit(X_tr, y_tr, validation_data=(X_val,y_val),
                     epochs=20, batch_size=32,
                     callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
                     verbose=1)

best_val = max(h.history['val_accuracy'])
resnet_sign.save('checkpoints/resnet_sign.h5')

# Compare with LeNet-5 (rebuild quickly for comparison)
lenet = models.Sequential([
    layers.Conv2D(6,(5,5),activation='tanh',input_shape=(32,32,1),padding='valid'),
    layers.AveragePooling2D(2,2), layers.Conv2D(16,(5,5),activation='tanh',padding='valid'),
    layers.AveragePooling2D(2,2), layers.Conv2D(120,(5,5),activation='tanh',padding='valid'),
    layers.Flatten(), layers.Dense(84,activation='tanh'), layers.Dense(4,activation='softmax')
])
lenet.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
h_ln = lenet.fit(X_tr, y_tr, validation_data=(X_val,y_val), epochs=20, batch_size=32,
                  callbacks=[EarlyStopping(patience=5, restore_best_weights=True)], verbose=0)

print("\n" + "="*60)
print(f"{'Model':<20} | {'Params':>8} | {'Val Acc':>8} | {'Residual?'}")
print("-"*60)
print(f"{'LeNet-5':<20} | {lenet.count_params():>8,} | {max(h_ln.history['val_accuracy']):>8.4f} | No")
print(f"{'Mini-ResNet18':<20} | {resnet_sign.count_params():>8,} | {best_val:>8.4f} | Yes")
print("="*60)

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Shape verification table (all 4 tests pass ✓)
# val_accuracy of Mini-ResNet18
# Comparison table: LeNet-5 vs Mini-ResNet18
# ─────────────────────────────────────────────
