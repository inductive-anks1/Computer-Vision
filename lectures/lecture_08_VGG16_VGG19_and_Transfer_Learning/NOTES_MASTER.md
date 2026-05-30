# Lecture 8 — VGG16, VGG19, and Transfer Learning: Master Notes

> The two most important ideas in this lecture: (1) why 3×3 kernels everywhere is a better design principle than mixed kernel sizes, and (2) why training a model from scratch is almost never the right choice when pre-trained ImageNet weights exist.

---

## 1. Why VGGNet? The Problem AlexNet Left Unsolved

### AlexNet's architectural messiness

AlexNet used kernels of different sizes at different depths: 11×11 in Conv1, 5×5 in Conv2, 3×3 in Conv3-5. This was pragmatic (large first kernel compresses a 224×224 input quickly) but it made systematic reasoning about the architecture difficult.

**The core question VGGNet (Simonyan & Zisserman, 2014) asked:**
> What if we design a network using ONLY 3×3 convolutions throughout, and study whether increasing depth systematically improves accuracy?

### The mathematical argument for 3×3 kernels

**Two stacked 3×3 conv layers have the same receptive field as one 5×5 layer:**

```
After 1×(3×3): each output neuron sees a 3×3 region of input
After 2×(3×3): each output neuron sees a 5×5 region of input
After 3×(3×3): each output neuron sees a 7×7 region of input
```

**But two 3×3 layers are BETTER than one 5×5 layer because:**

1. **Fewer parameters:**
   - 1×(5×5×C×C) = 25C² weights
   - 2×(3×3×C×C) = 18C² weights — 28% fewer parameters for the same receptive field

2. **More non-linearity:**
   - 1×(5×5): one ReLU application
   - 2×(3×3): two ReLU applications → the function space is strictly richer

3. **More feature interactions:**
   Each intermediate layer creates a new set of feature maps — the second 3×3 layer can combine features that the first layer has already detected.

This reasoning is why VGGNet, and almost every architecture after it, uses exclusively 3×3 kernels.

### What challenges did AlexNet have that VGGNet addressed?

| AlexNet Problem | VGGNet Solution |
|-----------------|-----------------|
| Mixed kernel sizes (hard to reason about) | Only 3×3 kernels (uniform, systematic) |
| Only 8 layers — limited depth | 16 or 19 layers — proven deeper is better |
| LRN normalization (complex, marginal benefit) | No LRN — simpler architecture |
| Architecture was ad-hoc | Systematic ablation study of depth (A/B/D/E configurations) |
| 11×11 first kernel is wasteful on small inputs | 3×3 first kernel works at any input scale |

---

## 2. VGG16 — Complete Architecture Analysis

**Paper:** "Very Deep Convolutional Networks for Large-Scale Image Recognition" (2014)
**Authors:** Karen Simonyan, Andrew Zisserman
**Task:** ILSVRC 2014 — 1,000-class ImageNet classification
**Input:** 224×224×3

### Block-by-Block Breakdown

```
Input:    (224, 224, 3)

━━━━━━━━━━━━ BLOCK 1 (features: edges, colour gradients) ━━━━━━━━━━━━
Conv1_1:  Conv2D(64, 3×3, relu, padding='same')  → (224, 224, 64)
Conv1_2:  Conv2D(64, 3×3, relu, padding='same')  → (224, 224, 64)
Pool1:    MaxPool(2×2, stride=2)                  → (112, 112, 64)
Params:   64×(9×3+1) + 64×(9×64+1) = 1,792 + 36,928 = 38,720

━━━━━━━━━━━━ BLOCK 2 (features: textures, local patterns) ━━━━━━━━━━━━
Conv2_1:  Conv2D(128, 3×3, relu, padding='same') → (112, 112, 128)
Conv2_2:  Conv2D(128, 3×3, relu, padding='same') → (112, 112, 128)
Pool2:    MaxPool(2×2, stride=2)                  → (56, 56, 128)
Params:   128×(9×64+1) + 128×(9×128+1) = 73,856 + 147,584 = 221,440

━━━━━━━━━━━━ BLOCK 3 (features: object parts, corners) ━━━━━━━━━━━━
Conv3_1:  Conv2D(256, 3×3, relu, padding='same') → (56, 56, 256)
Conv3_2:  Conv2D(256, 3×3, relu, padding='same') → (56, 56, 256)
Conv3_3:  Conv2D(256, 3×3, relu, padding='same') → (56, 56, 256)
Pool3:    MaxPool(2×2, stride=2)                  → (28, 28, 256)
Params:   256×(9×128+1) + 2×[256×(9×256+1)] = 295,168 + 2×590,080 = 1,475,328 (block total ≈ 1.47M)

━━━━━━━━━━━━ BLOCK 4 (features: shapes, mid-level structure) ━━━━━━━━━━━━
Conv4_1:  Conv2D(512, 3×3, relu, padding='same') → (28, 28, 512)
Conv4_2:  Conv2D(512, 3×3, relu, padding='same') → (28, 28, 512)
Conv4_3:  Conv2D(512, 3×3, relu, padding='same') → (28, 28, 512)
Pool4:    MaxPool(2×2, stride=2)                  → (14, 14, 512)
Params:   512×(9×256+1) + 2×[512×(9×512+1)] = 1,180,160 + 2×2,359,808 ≈ 5.9M

━━━━━━━━━━━━ BLOCK 5 (features: high-level semantics) ━━━━━━━━━━━━
Conv5_1:  Conv2D(512, 3×3, relu, padding='same') → (14, 14, 512)
Conv5_2:  Conv2D(512, 3×3, relu, padding='same') → (14, 14, 512)
Conv5_3:  Conv2D(512, 3×3, relu, padding='same') → (14, 14, 512)
Pool5:    MaxPool(2×2, stride=2)                  → (7, 7, 512)
Params:   3 × [512×(9×512+1)] ≈ 7.08M

━━━━━━━━━━━━ FULLY CONNECTED HEAD ━━━━━━━━━━━━
Flatten:  7×7×512 = 25,088

FC6:      Dense(4096, relu) + Dropout(0.5)
          Params: (25088+1) × 4096 = 102,764,544  ← largest single layer

FC7:      Dense(4096, relu) + Dropout(0.5)
          Params: (4096+1) × 4096 = 16,781,312

FC8:      Dense(1000, softmax)
          Params: (4096+1) × 1000 = 4,097,000
```

### VGG16 Parameter Summary

| Component | Parameters |
|-----------|-----------|
| Block 1 | 38,720 |
| Block 2 | 221,440 |
| Block 3 | ~1.48M |
| Block 4 | ~5.90M |
| Block 5 | ~7.08M |
| **Total Conv** | **~14.7M** |
| FC6 | ~102.8M |
| FC7 | ~16.8M |
| FC8 | ~4.1M |
| **Total FC** | **~123.7M** |
| **GRAND TOTAL** | **~138.4M** |

**Critical observation:** The 5 conv blocks together have only ~14.7M parameters. The 3 dense layers have ~123.7M. This confirms what you saw in AlexNet — **the dense head is the parameter bottleneck**, not the convolutional feature extractor. This is why modern architectures (ResNet, EfficientNet) replace FC layers with GAP.

### Key Design Principles

1. **Uniform 3×3 kernels everywhere** — the signature VGGNet choice
2. **Doubling filter counts per block:** 64 → 128 → 256 → 512 → 512
   (Why stop at 512? The researchers found no benefit from going to 1024 — the feature vocabulary saturates)
3. **All padding='same'** — spatial dimensions preserved within each block, only pooling reduces them
4. **5 pooling operations** — 224 → 112 → 56 → 28 → 14 → 7 (halved 5 times = 2⁵ = 32× reduction)

---

## 3. VGG19 — The Deeper Variant

VGG19 adds one more conv layer to Blocks 3, 4, and 5:

```
VGG16 blocks:  2-2-3-3-3  (13 conv layers total)
VGG19 blocks:  2-2-4-4-4  (16 conv layers total)
```

### VGG16 vs VGG19 Comparison

| Property | VGG16 | VGG19 |
|----------|-------|-------|
| Conv layers | 13 | 16 |
| Dense layers | 3 | 3 |
| Total params | ~138M | ~143M |
| Block 3 conv | 3 | 4 |
| Block 4 conv | 3 | 4 |
| Block 5 conv | 3 | 4 |
| ImageNet top-5 error | 7.3% | 7.1% |
| Training time | Baseline | ~25% longer |

**When to choose VGG19 over VGG16:**
- You have abundant compute and time
- Your task benefits from slightly deeper features (complex textures, fine-grained classification)
- Marginal accuracy improvement (~0.2% top-5) usually doesn't justify the extra training time

**Practical rule:** Start with VGG16. Switch to VGG19 only if you've exhausted other improvements (augmentation, regularization, learning rate tuning) and still need more capacity.

### Keras Implementation

```python
# VGG16 using Keras Applications (pre-built, production-ready)
from tensorflow.keras.applications import VGG16, VGG19

vgg16 = VGG16(weights='imagenet', include_top=True, input_shape=(224,224,3))
vgg19 = VGG19(weights='imagenet', include_top=True, input_shape=(224,224,3))
```

---

## 4. Transfer Learning — The Big Idea

### Why training from scratch is almost always wrong

**The problem:** You have 1,000 driving scene images. VGG16 has 138M parameters. The model can memorize 1,000 images perfectly without learning anything general. Result: 95% training accuracy, 45% val accuracy.

**The key insight:** The first 4 blocks of VGG16 trained on ImageNet have already learned:
- Block 1: edges (horizontal, vertical, diagonal) at all orientations
- Block 2: textures and local patterns
- Block 3: object parts, corners, junctions
- Block 4: mid-level structures (wheels, windows, faces)
- Block 5: high-level semantic features (car shapes, pedestrian postures)

These features are **universal** — they transfer to almost any vision task. You don't need to re-learn "what an edge is" for your self-driving dataset.

### The Three Transfer Learning Strategies

```
STRATEGY 1: Feature Extraction (Freeze ALL conv layers, train only head)
─────────────────────────────────────────────────────────────────────────
Use when:
  - Your dataset is small (< 1,000 images per class)
  - Your data is similar to ImageNet (natural images, objects)
  - You need fast training

Action:
  for layer in base_model.layers:
      layer.trainable = False    ← ALL frozen

Add custom head → train with normal LR (0.001)
Training time: very fast (only head parameters update)
Risk: may underfit if your domain is very different from ImageNet


STRATEGY 2: Fine-tuning (Freeze early layers, unfreeze later layers)
─────────────────────────────────────────────────────────────────────────
Use when:
  - Your dataset is medium size (1,000-10,000 images per class)
  - Your data has some differences from ImageNet

Action:
  for layer in base_model.layers[:13]:   ← freeze blocks 1-4
      layer.trainable = False
  for layer in base_model.layers[13:]:   ← unfreeze block 5
      layer.trainable = True

CRITICAL: Use very low LR (0.0001) — fine-tuning with high LR destroys weights
          Never fine-tune from random initialization (pre-train head first)


STRATEGY 3: Full Fine-tuning (Unfreeze all layers)
─────────────────────────────────────────────────────────────────────────
Use when:
  - Your dataset is large (10,000+ images per class)
  - Your domain is very different from ImageNet (medical, satellite, microscopy)

Action:
  for layer in base_model.layers:
      layer.trainable = True

Use very low LR throughout (0.00001 to 0.0001)
Risk: if dataset is small, catastrophic forgetting (pre-trained weights overwritten)
```

### The Decision Framework

```
Your dataset size:
  < 1,000 images total       → Feature Extraction (Strategy 1)
  1,000–10,000 images         → Fine-tuning last 1-2 blocks (Strategy 2)
  > 10,000 images             → Full fine-tuning (Strategy 3)

Domain similarity to ImageNet:
  Similar (photos, objects)   → Fewer layers to fine-tune
  Different (X-rays, SAR)     → More layers to fine-tune (early features don't transfer)
```

---

## 5. Transfer Learning in Keras — Exact Code Pattern

### Step 1: Load the base model (no top)

```python
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models

base_model = VGG16(
    weights='imagenet',     # load ImageNet pre-trained weights
    include_top=False,      # EXCLUDE the Dense(4096, 4096, 1000) head
    input_shape=(224, 224, 3)
)
```

**`include_top=False`** removes FC6, FC7, FC8 (the 1000-class ImageNet head).
Output shape is now `(7, 7, 512)` — the final conv feature map.

### Step 2: Freeze the base (Feature Extraction)

```python
base_model.trainable = False
# OR equivalently:
for layer in base_model.layers:
    layer.trainable = False
```

### Step 3: Add custom head for your task

```python
model = models.Sequential([
    base_model,
    layers.Flatten(),           # (7,7,512) → 25,088
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(4, activation='softmax')  # your N classes
])
```

### Step 4: Compile with low learning rate

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
```

**Why lower LR (0.0001 vs default 0.001)?**
The base model's conv weights are frozen, but the head weights start randomly initialized. A standard LR (0.001) still risks overshooting during head training and can destabilize training. 0.0001 gives stable convergence.

---

## 6. Fine-Tuning in Keras — Exact Code Pattern

Fine-tuning is a **two-stage** process. Never skip stage 1.

### Stage 1: Train the head first (frozen base)

```python
# Freeze everything
base_model.trainable = False
model.compile(optimizer=Adam(0.0001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history_stage1 = model.fit(train_ds, validation_data=val_ds, epochs=10)
```

### Stage 2: Unfreeze later layers and fine-tune with very low LR

```python
# VGG16 layer count: 19 layers total (blocks 1-5 + pooling layers)
# Block 5 starts at layer index 15 (conv5_1, conv5_2, conv5_3)
# Class notebook froze first 13 layers (blocks 1-4):

base_model.trainable = True
for layer in base_model.layers[:13]:   # freeze blocks 1-4
    layer.trainable = False
for layer in base_model.layers[13:]:   # unfreeze block 5
    layer.trainable = True

# CRITICAL: recompile after changing trainable attributes
model.compile(
    optimizer=Adam(learning_rate=1e-5),  # 10× lower than stage 1
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
history_stage2 = model.fit(train_ds, validation_data=val_ds, epochs=10)
```

### Why you MUST recompile after changing `trainable`

Keras's optimizer maintains a momentum state for each parameter. After changing `trainable=False/True`, the optimizer's internal state needs to be reset and the set of parameters to optimize must be rebuilt. Without recompile, you might be optimizing the wrong set of parameters.

### VGG16 layer indices for fine-tuning

```
Layer index 0:   input_1
Layers 1-4:      block1_conv1, block1_conv2, block1_pool  (Block 1)
Layers 4-7:      block2_conv1, block2_conv2, block2_pool  (Block 2)
Layers 7-11:     block3_conv1..3, block3_pool             (Block 3)
Layers 11-15:    block4_conv1..3, block4_pool             (Block 4)
Layers 15-19:    block5_conv1..3, block5_pool             (Block 5)

Freeze first 13 → keeps Blocks 1-4 frozen, unfreezes Block 5
Freeze first 7  → keeps Blocks 1-2 frozen, unfreezes Blocks 3-5
Freeze first 0  → all layers trainable (full fine-tuning)
```

---

## 7. When to Use VGG vs Other Architectures

### Reasons to use VGG in 2024

1. **Education and debugging:** VGG's uniform architecture makes it the easiest to understand and modify. When you're learning, VGG is the right choice.
2. **Feature visualization:** VGG16 feature maps are widely studied (Zeiler & Fergus paper was done on AlexNet/ZFNet, but the same tools work on VGG). Excellent for understanding what the network sees.
3. **Style transfer:** VGG16 features are the standard backbone for neural style transfer (Gatys et al. 2015).
4. **Transfer learning baselines:** VGG16 is a reliable baseline to compare against before trying ResNet or EfficientNet.

### Reasons NOT to use VGG in production

1. **138M parameters is very large** — inference is slow, memory is high. MobileNetV2 achieves similar accuracy with 3.4M parameters.
2. **No skip connections** — ResNet's residual connections make it much easier to train deep networks.
3. **Dense head is wasteful** — 123M of 138M parameters are in FC layers. GAP-based architectures are far more efficient.
4. **EfficientNet dominates** — same accuracy with 8× fewer parameters.

### Self-Driving Use Case Matrix

| Task | Recommended Architecture | Reason |
|------|-------------------------|--------|
| Real-time (30fps) dashcam | MobileNetV2 or LeNet | Speed critical |
| Scene classification | VGG16 TL or backbone_v1 | Medium accuracy OK |
| Production backbone | ResNet-50 (Lecture 9) | Best accuracy/speed tradeoff |
| Transfer learning baseline | VGG16 | Well-studied, reliable |
| Fine-grained sign reading | VGG16 fine-tuned | High accuracy needed |

---

## 8. Why VGG16 Training from Scratch Gives "Very Bad Results"

The class notebook explicitly marks one section "Very Bad Results" — this was the from-scratch training. Why?

1. **Dataset too small:** The chest X-ray dataset used in class has ~4,000 training images. VGG16 needs millions of examples to train its 138M parameters effectively.

2. **The FC head is the bottleneck:** FC6 alone has 102M parameters. With only 4,000 training examples, this single layer memorizes training data immediately.

3. **Deep networks need very specific initialization:** Without careful learning rate scheduling and initialization, gradients don't flow properly through 16 layers. From scratch, VGG16 is hard to train.

4. **Pre-trained weights solve all these problems:** ImageNet training took weeks on multiple GPUs, exposed the network to 1.2M carefully labeled images. You get all that learning for free by using `weights='imagenet'`.

**This is the practical lesson:** Never train VGG16 (or any large architecture) from scratch on a small dataset. Always use transfer learning.

---

## 9. Connection to the Self-Driving Pipeline

```
dashcam_frame (224×224×3)
         ↓
VGG16 base (ImageNet pre-trained)
  Block 1-3: edges, textures, patterns  ← FROZEN (don't touch what works)
  Block 4-5: object parts, semantics    ← FINE-TUNED on driving data
         ↓
Custom head:
  Flatten / GAP → Dense → Softmax
  (day_highway, day_city, night, parking)
         ↓
backbone_v2.py (this lecture's pipeline module)
```

The progression in your pipeline:
- `backbone_v1.py` (Lecture 5): 4-block CNN from scratch — ~100K params, limited accuracy
- `backbone_v2.py` (This lecture): VGG16 transfer learning — 138M params, fast training, high accuracy
- `backbone_v3.py` (Lecture 16): MobileNetV2 transfer learning — 3.4M params, real-time ready
