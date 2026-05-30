# Lecture 08 — Assignment 2: Experiment — 3 Transfer Learning Strategies Compared
# Task: From-scratch vs Feature Extraction vs Fine-tuning on driving scene classification.
# Prior concepts: Lecture 6 (callbacks, augmentation), Lecture 7 (AlexNet dropout)
# Required metric: full comparison table (trainable params, time, val_acc, gap)

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.layers import Input
import time, os

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: 4-class driving dataset at 224×224
# ─────────────────────────────────────────────

def make_scene(class_idx, n=80, size=224):
    imgs = []
    for _ in range(n):
        base = np.random.randint(50+class_idx*40, 100+class_idx*40, (size, size, 3), dtype=np.uint8)
        if class_idx == 0:
            base[size//2-4:size//2+4, :, :] = 210
        elif class_idx == 1:
            for _ in range(10):
                r, c = np.random.randint(0, size-20, 2)
                base[r:r+20, c:c+20, :] = np.random.randint(50, 255, 3, dtype=np.uint8)
        elif class_idx == 2:
            base = np.random.randint(5, 50, (size, size, 3), dtype=np.uint8)
            for _ in range(6):
                r, c = np.random.randint(20, size-20, 2)
                base[r:r+8, c:c+8, :] = np.random.randint(180, 255, (8, 8, 3), dtype=np.uint8)
        else:
            for row in range(0, size, 40): base[row:row+3, :, :] = 200
            for col in range(0, size, 40): base[:, col:col+3, :] = 200
        imgs.append(base.astype(np.float32) / 255.0)
    return np.stack(imgs)

N = 80
X = np.concatenate([make_scene(i, N) for i in range(4)])
y = np.concatenate([np.full(N, i, dtype=np.int32) for i in range(4)])
idx = np.random.permutation(len(X)); X, y = X[idx], y[idx]
split = int(0.8 * len(X))
X_tr, X_val = X[:split], X[split:]
y_tr, y_val = y[:split], y[split:]
print(f"Dataset: {X.shape}")

std_callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6),
]

# ─────────────────────────────────────────────
# STEP 2: Experiment A — From Scratch (baseline showing failure)
# ─────────────────────────────────────────────

def run_scratch():
    print("\n" + "="*50 + "\nEXPERIMENT A: VGG16 From Scratch\n" + "="*50)
    from tensorflow.keras.layers import Rescaling

    model = models.Sequential(name='VGG16-Scratch')
    model.add(layers.Input(shape=(224, 224, 3)))
    model.add(Rescaling(1./255))
    # Block 1
    model.add(layers.Conv2D(64,(3,3),padding='same',activation='relu'))
    model.add(layers.Conv2D(64,(3,3),padding='same',activation='relu'))
    model.add(layers.MaxPooling2D(2,2))
    # Block 2
    model.add(layers.Conv2D(128,(3,3),padding='same',activation='relu'))
    model.add(layers.Conv2D(128,(3,3),padding='same',activation='relu'))
    model.add(layers.MaxPooling2D(2,2))
    # Blocks 3-5 abbreviated for speed
    model.add(layers.Conv2D(256,(3,3),padding='same',activation='relu'))
    model.add(layers.Conv2D(256,(3,3),padding='same',activation='relu'))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Conv2D(512,(3,3),padding='same',activation='relu'))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Conv2D(512,(3,3),padding='same',activation='relu'))
    model.add(layers.MaxPooling2D(2,2))
    model.add(layers.Flatten())
    model.add(layers.Dense(512, activation='relu'))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(4, activation='softmax'))

    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    trainable = model.count_params()
    t0 = time.time()
    h = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=15, batch_size=8,
                  callbacks=std_callbacks, verbose=0)
    return trainable, time.time()-t0, h

# ─────────────────────────────────────────────
# STEP 3: Experiment B — Feature Extraction (frozen base)
# ─────────────────────────────────────────────

def run_feature_extraction():
    print("\n" + "="*50 + "\nEXPERIMENT B: Feature Extraction (frozen base)\n" + "="*50)

    # TODO: Load VGG16 with ImageNet weights, no top
    base_model = VGG16(weights='imagenet', include_top=False,
                       input_tensor=Input(shape=(224, 224, 3)))

    # TODO: Freeze ALL base layers
    # base_model.trainable = False

    # TODO: Build model with custom head
    # model = models.Sequential([
    #     base_model,
    #     layers.GlobalAveragePooling2D(),
    #     layers.Dense(512, activation='relu'),
    #     layers.Dropout(0.5),
    #     layers.Dense(4, activation='softmax'),
    # ])
    # Note: trainable params = only the head
    # model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), ...)

    # --- YOUR CODE HERE ---

    trainable = sum(np.prod(v.shape) for v in model.trainable_variables)
    t0 = time.time()
    h = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=15, batch_size=8,
                  callbacks=std_callbacks, verbose=1)
    return trainable, time.time()-t0, h

# ─────────────────────────────────────────────
# STEP 4: Experiment C — Fine-tuning (Stage 1 frozen → Stage 2 unfreeze Block 5)
# ─────────────────────────────────────────────

def run_fine_tuning():
    print("\n" + "="*50 + "\nEXPERIMENT C: Fine-tuning (Block 5 unfrozen)\n" + "="*50)

    base_model = VGG16(weights='imagenet', include_top=False,
                       input_tensor=Input(shape=(224, 224, 3)))

    # Stage 1: frozen base
    base_model.trainable = False
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(4, activation='softmax'),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    print("Stage 1: training head (10 epochs)")
    h1 = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=10, batch_size=8, verbose=0)
    print(f"  Stage 1 best val_acc: {max(h1.history['val_accuracy']):.4f}")

    # Stage 2: unfreeze Block 5 (layers index 15+)
    # TODO: Freeze layers[:15], unfreeze layers[15:]
    # base_model.trainable = True
    # for layer in base_model.layers[:15]:
    #     layer.trainable = False
    # for layer in base_model.layers[15:]:
    #     layer.trainable = True
    # CRITICAL: recompile with very low learning rate
    # model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), ...)

    # --- YOUR CODE HERE ---

    trainable_s2 = sum(np.prod(v.shape) for v in model.trainable_variables)
    t0 = time.time()
    print("Stage 2: fine-tuning Block 5 (10 epochs)")
    h2 = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=10, batch_size=8,
                   callbacks=std_callbacks, verbose=1)
    elapsed = time.time() - t0
    model.save('checkpoints/backbone_v2_ft.h5')
    return trainable_s2, elapsed, h2

# ─────────────────────────────────────────────
# STEP 5: Run all experiments and print comparison
# ─────────────────────────────────────────────

results = {}

tr_a, time_a, hist_a = run_scratch()
results['A: From Scratch'] = dict(
    trainable=tr_a, time_s=time_a,
    train_acc=hist_a.history['accuracy'][-1],
    val_acc=max(hist_a.history['val_accuracy']),
    gap=hist_a.history['accuracy'][-1] - hist_a.history['val_accuracy'][-1]
)

tr_b, time_b, hist_b = run_feature_extraction()
results['B: Feature Extrac'] = dict(
    trainable=tr_b, time_s=time_b,
    train_acc=hist_b.history['accuracy'][-1],
    val_acc=max(hist_b.history['val_accuracy']),
    gap=hist_b.history['accuracy'][-1] - hist_b.history['val_accuracy'][-1]
)

tr_c, time_c, hist_c = run_fine_tuning()
results['C: Fine-tuning'] = dict(
    trainable=tr_c, time_s=time_c,
    train_acc=hist_c.history['accuracy'][-1],
    val_acc=max(hist_c.history['val_accuracy']),
    gap=hist_c.history['accuracy'][-1] - hist_c.history['val_accuracy'][-1]
)

print("\n" + "="*90)
print(f"{'Experiment':<22}|{'Tr.Params':>12}|{'Time':>8}|{'TrainAcc':>10}|{'ValAcc':>8}|{'Gap':>8}")
print("-"*90)
for name, r in results.items():
    print(f"{name:<22}|{r['trainable']:>12,}|{r['time_s']:>7.1f}s|"
          f"{r['train_acc']:>10.4f}|{r['val_acc']:>8.4f}|{r['gap']:>8.4f}")
print("="*90)

# ─────────────────────────────────────────────
# STEP 6: Answer in comments
# ─────────────────────────────────────────────

# Q1: How much faster is Experiment B (feature extraction) vs A (from scratch)?
#     What explains the speed difference?
# A1: TODO

# Q2: Does fine-tuning (C) improve over feature extraction (B)?
#     By what margin (absolute val_acc difference)?
# A2: TODO

# Q3: For a production dashcam with 500 labeled images, which strategy?
# A3: TODO

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Full comparison table
# Answers to Q1-Q3
# ─────────────────────────────────────────────
