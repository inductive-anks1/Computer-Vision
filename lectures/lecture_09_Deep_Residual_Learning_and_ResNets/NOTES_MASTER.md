# Lecture 9 — Deep Residual Learning: ResNets, Skip Connections, and Architecture: Master Notes

> The most important architecture paper ever written for deep learning. Every modern architecture — EfficientNet, MobileNet, YOLO, ViT, Segment Anything — uses residual connections. Understanding WHY ResNet works is understanding how modern deep learning is possible.

---

## 1. The Problem: The Degradation of Plain Networks

### The observation that started everything

In 2015, Microsoft Research ran a simple experiment. They trained a 20-layer plain network (VGG-style) and a 56-layer plain network on CIFAR-10. The result was counterintuitive:

**The 56-layer network had HIGHER training error than the 20-layer network.**

This is not overfitting. Overfitting means low training error, high test error. Here, training error itself was worse. The 56-layer network could not even fit the training data as well as the smaller network.

From the slides:
> "In plain networks, as the number of layers increases, the training and test error is getting worse, even after using all of the techniques like Dropout, ReLU, BN, etc."

> "Training and test error of a deep neural network are worse than a small network architecture even after 1000s of epochs."

### Why does this happen?

**Not overfitting.** Adding layers to a plain network should, in theory, be no worse than the shallow network — the deeper network could simply learn the added layers as identity functions. But in practice, gradient-based optimization can't find this identity mapping solution.

**The root cause: vanishing gradients.** In a 56-layer network, the gradient of the loss with respect to the first layer's weights requires multiplying through 56 Jacobian matrices via the chain rule:

```
∂L/∂W₁ = ∂L/∂W₅₆ × ∂W₅₆/∂W₅₅ × ... × ∂W₂/∂W₁
```

Each multiplication can shrink the gradient exponentially. By the time it reaches layer 1, the gradient is effectively zero — the early layers stop learning entirely. BatchNorm, careful initialization, and ReLU help but don't fully solve this for very deep networks.

### The key insight of ResNet

What if instead of asking a layer to learn the full transformation `H(x)`, we ask it to learn only the **residual** `F(x) = H(x) - x`?

Then the full transformation becomes: `H(x) = F(x) + x`

**Why is this easier?** If the optimal transformation is close to identity (layer doesn't need to do much), then `F(x) ≈ 0` — the layer just needs to learn to produce near-zero output, which is easier than learning to reproduce the exact identity function `H(x) = x` from scratch.

---

## 2. Why Is It Called "Residual"?

**Residual = what remains after subtraction.**

In mathematics, the residual is the difference between what you want and what you already have:
```
Residual = Target - Input
         = H(x) - x
         = F(x)
```

The layers inside a residual block learn this **residual** `F(x)`, not the full mapping `H(x)`. The identity `x` is added back via the skip connection:

```
Output = F(x) + x
       = Residual + Identity
```

**Analogy:** Imagine you're trying to write the number 100 on a whiteboard. Plain network: erase everything and write 100. Residual network: the board already shows 95 (the skip connection carries the input), and your layer just needs to add 5 (the residual). Writing small corrections is easier than writing from scratch.

---

## 3. Skip Connections — The Architecture of Residual Blocks

### What is a skip connection?

A skip connection (also called shortcut connection or identity connection) is a direct path that carries the input `x` **around** the convolutional layers, and then **adds** it back to the convolution output at the end of the block.

```
     x ────────────────────────────── skip ──────┐
     │                                             ↓
     └── Conv → BN → ReLU → Conv → BN ──── (+) → ReLU → output
                       F(x)                  ↑
                                             x
```

The `(+)` is an **element-wise addition**, not concatenation. Both tensors must have the same spatial dimensions and channel depth.

### Block Type 1: Basic Block (ResNet-18, ResNet-34)

```
Input x (H, W, C)
  │
  ├──── Conv2D(C, 3×3, same) → BN → ReLU
  │     Conv2D(C, 3×3, same) → BN
  │
  └──── (skip: identity x if same shape, else 1×1 Conv if channels change)
         ↓
        ADD → ReLU → Output (H, W, C)
```

**Keras implementation:**
```python
def basic_block(x, filters, stride=1):
    shortcut = x
    x = layers.Conv2D(filters, 3, strides=stride, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, 3, strides=1, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    return x
```

**Parameter count (basic block, C=64):**
- Conv1: 64×(3×3×64) = 36,864
- Conv2: 64×(3×3×64) = 36,864
- Total: ~73,728 (without BN)

### Block Type 2: Bottleneck Block (ResNet-50, ResNet-101, ResNet-152)

The bottleneck replaces one basic block with a three-layer structure. For a block with `filters=64`:

```
Input x (H, W, 256)
  │
  ├──── Conv2D(64, 1×1, same)  → BN → ReLU    (reduce: 256→64 channels)
  │     Conv2D(64, 3×3, same)  → BN → ReLU    (process: 64→64 channels)
  │     Conv2D(256, 1×1, same) → BN            (expand: 64→256 channels)
  │
  └──── (skip: identity or 1×1 projection)
         ↓
        ADD → ReLU → Output (H, W, 256)
```

**Why "bottleneck"?** The channel count is squeezed down from 256 to 64 (the "bottleneck") and then expanded back to 256. The expensive 3×3 conv happens on the reduced 64-channel space instead of 256 channels. This is 9× more compute-efficient.

**Parameter comparison:**
- Basic block (C=256): 2 × (3×3×256×256) = 1,179,648
- Bottleneck (C=64, expand to 256): 1×1×256×64 + 3×3×64×64 + 1×1×64×256 = 16,384 + 36,864 + 16,384 = 69,632 — **17× fewer parameters!**

**Keras implementation (from class notebook):**
```python
def residual_block(x, filters, stride=1):
    shortcut = x
    # 1×1 reduce
    x = layers.Conv2D(filters, 1, strides=stride, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    # 3×3 process
    x = layers.Conv2D(filters, 3, strides=1, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    # 1×1 expand
    x = layers.Conv2D(filters * 4, 1, strides=1, padding='same')(x)
    x = layers.BatchNormalization()(x)
    # Projection shortcut if dimensions change
    if stride != 1 or shortcut.shape[-1] != filters * 4:
        shortcut = layers.Conv2D(filters * 4, 1, strides=stride, padding='same')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    return x
```

---

## 4. Identity Shortcut vs Projection Shortcut

### When dimensions match: Identity Shortcut

If input and output have the same spatial dimensions AND same channel depth, the skip connection is a **pure identity** — the input is added directly with no transformation.

**Example:** Any block in the middle of a ResNet stage where stride=1 and channels don't change.

```
Input:  (56, 56, 64)  ──skip (identity)──▶  (56, 56, 64)
Output: (56, 56, 64)
x + F(x) → both (56, 56, 64) → ADD works directly
```

### When dimensions don't match: Projection Shortcut

Between ResNet stages, stride=2 (spatial dimensions halve) AND channel count doubles. You can't add `(56, 56, 64)` to `(28, 28, 128)` — shapes are incompatible.

**From the class slides:**
> "Task is to match the size and shape of the input to output."

**Two methods (from slides):**
1. **Padding:** Zero-pad the input to match the channel count, then apply stride to match spatial size
2. **1×1 Conv (projection):** Apply `Conv2D(128, 1×1, stride=2)` to the shortcut path — this simultaneously halves spatial size (via stride=2) and doubles channels (via 128 filters)

**Why 1×1 conv is preferred:**
- Padding adds no learnable parameters (may limit capacity)
- 1×1 conv learns the optimal linear projection

**The math (from slides):**
```
Input:  56 × 56 × 64
Output after conv path: 28 × 28 × 128

1×1 shortcut:  floor((56 - 1 + 0) / 2) + 1 = 28  → (28, 28, 128) ✓
```

---

## 5. ReLU(ReLU(x)) = ReLU(x) — Why This Matters

From the class slides (the key insight about skip connections and activation):

```
ReLU(x) = { x  if x ≥ 0
           { 0  if x < 0

Case 1: x > 0 → ReLU(x) = x     → ReLU(ReLU(x)) = ReLU(x) = x
Case 2: x < 0 → ReLU(x) = 0     → ReLU(ReLU(x)) = ReLU(0) = 0

Therefore: ReLU(ReLU(x)) = ReLU(x)
```

**Why this matters for skip connections:**

The residual block applies ReLU after the addition `F(x) + x`. If the skip connection carried `ReLU(x)` (the previous activation), applying ReLU again at the block output is fine because `ReLU(ReLU(x)) = ReLU(x)` — you don't lose information.

This idempotency property means that even if the skip connection passes through many ReLU activations, the information is not corrupted — it either passes through unchanged (positive) or is zeroed (negative, already zero from the previous ReLU).

---

## 6. Why ResNets Work — The Three Takeaways

From the class slides ("Takeaways — Residual Networks"):

**Takeaway 1: Adding more layers won't hurt performance**

Because of skip connections, if a new layer is useless (learns nothing), the worst case is that `F(x) ≈ 0` and the block output is just `0 + x = x` (identity). The skip connection guarantees that extra layers can NEVER hurt — they either help or they contribute nothing.

**Takeaway 2: Useful layers improve, useless layers are bypassed**

- If new layers learn something useful → you get more performance (lower loss)
- If new layers are useless → skip connections carry the input forward unchanged

**Takeaway 3: Backpropagation advantage**

The gradient now flows through TWO paths: the conv path AND the skip path. Via the chain rule:

```
∂L/∂x = ∂L/∂(F(x)+x) × (∂F(x)/∂x + ∂x/∂x)
       = ∂L/∂output × (∂F(x)/∂x + 1)
```

The `+1` term means the gradient is **never zero from the skip path alone** — it's always at least `∂L/∂output`. This prevents vanishing gradients even in 152-layer networks.

---

## 7. ResNet Architecture Family

### The ResNet Table (from the paper)

| Architecture | Block Type | Stage 2 | Stage 3 | Stage 4 | Stage 5 | Total |
|-------------|-----------|---------|---------|---------|---------|-------|
| ResNet-18 | Basic | 2 | 2 | 2 | 2 | 18 |
| ResNet-34 | Basic | 3 | 4 | 6 | 3 | 34 |
| ResNet-50 | Bottleneck | 3×3 | 4×3 | 6×3 | 3×3 | 50 |
| ResNet-101 | Bottleneck | 3×3 | 4×3 | 23×3 | 3×3 | 101 |
| ResNet-152 | Bottleneck | 3×3 | 8×3 | 36×3 | 3×3 | 152 |

Each stage's blocks repeat `n_blocks × 3 layers` (for bottleneck) = total layers (plus initial conv + final FC = 2 more layers).

### ResNet-50 Full Architecture

```
Input: (224, 224, 3)

Conv1:   Conv2D(64, 7×7, stride=2, same) → BN → ReLU  → (112, 112, 64)
Pool:    MaxPool(3×3, stride=2, same)                  → (56, 56, 64)

Stage 2: 3 × bottleneck(64)  → output channels: 64×4 = 256  → (56, 56, 256)
Stage 3: 4 × bottleneck(128) → output channels: 128×4 = 512 → (28, 28, 512)
Stage 4: 6 × bottleneck(256) → output channels: 256×4 = 1024→ (14, 14, 1024)
Stage 5: 3 × bottleneck(512) → output channels: 512×4 = 2048→ (7, 7, 2048)

GAP:     GlobalAveragePooling2D → (2048,)
Output:  Dense(1000, softmax) → (1000,)
```

### Layer count for ResNet-50
- Conv1: 1
- Stage 2: 3 blocks × 3 layers = 9
- Stage 3: 4 blocks × 3 layers = 12
- Stage 4: 6 blocks × 3 layers = 18
- Stage 5: 3 blocks × 3 layers = 9
- Output Dense: 1
- **Total: 1 + 9 + 12 + 18 + 9 + 1 = 50** ✓

### ImageNet Results from the Paper

| Model | Top-1 Error | Top-5 Error |
|-------|------------|------------|
| VGG-16 | 28.07% | 9.33% |
| GoogLeNet | — | 9.15% |
| plain-34 | 28.54% | 10.02% |
| ResNet-34 A | 25.03% | 7.76% |
| ResNet-34 C | 24.19% | 7.40% |
| ResNet-50 | 22.85% | 6.71% |
| ResNet-101 | 21.75% | 6.05% |
| **ResNet-152** | **21.43%** | **5.71%** |

Key comparison: ResNet-34 beats the 34-layer plain network AND beats VGG-16, while ResNet-152 achieves superhuman-approaching performance.

---

## 8. BatchNormalization in ResNet — Every Layer

Every conv in a ResNet block is followed by BatchNormalization. This is why ResNet can train successfully at 50–152 layers where previous architectures couldn't.

**The pattern:** `Conv2D (use_bias=False) → BatchNorm → ReLU`

Why `use_bias=False`? BatchNorm has its own bias parameter (β). A conv bias added before BN is redundant — BN will subtract it out in the normalization step.

BatchNorm in ResNet serves three roles:
1. **Training stability:** Normalizes activations after each layer, preventing internal covariate shift
2. **Implicit regularization:** Adds noise via batch statistics (acts like a weak dropout)
3. **Higher learning rates:** Normalizing activations means you can use larger LRs without divergence

---

## 9. Self-Driving Car Applications of Residual Connections

### Use Case 1: Scene Classification (current pipeline use)
ResNet-50 → `backbone_v3.py` — the best-accuracy backbone for driving scene classification.
ResNet beats backbone_v1 (custom 4-block CNN) and backbone_v2 (VGG) by significant margins.

### Use Case 2: Pedestrian Detection (patch classification)
A 96×96×3 crop from the dashcam → ResNet-18 classifier → pedestrian / not-pedestrian.
LeNet is too simple (misses subtle features). VGG overfits. ResNet-18 hits the sweet spot.

### Use Case 3: Adverse Condition Classification
Rain, fog, snow, glare → classify current driving condition → modulate other pipeline modules.
ResNet-50 trained on augmented (rain/fog) driving images.

### Use Case 4: Traffic Sign Fine-Grained Classification
30/50/60/80/stop/yield → fine-grained 32×32 classification.
ResNet-18 transfer learning: much better than LeNet-5 (Lecture 7) while still fast.

### Use Case 5: Lane Departure Warning
Binary patch classifier: patch centered on current lane position → within lane / departing.
ResNet-18 with residual connections handles scale variation better than plain CNNs.

```
Full pipeline:
dashcam (224×224×3)
  ↓
backbone_v3 (ResNet-50 TL) → scene class
  ↓
object_detector (Lecture 17)
  ↓
sign_reader (ResNet-18 TL) → speed limit
  ↓
lane_monitor (ResNet-18 binary) → within/departing
  ↓
pipeline.py → annotated frame + JSON
```
