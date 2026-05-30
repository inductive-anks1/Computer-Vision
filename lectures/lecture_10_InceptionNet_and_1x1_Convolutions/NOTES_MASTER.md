# Lecture 10 — InceptionNet (GoogLeNet): Going Wider, Not Just Deeper — Master Notes

> The architecture that won ILSVRC 2014 with 6.7% top-5 error and only 6.8M parameters — 20× fewer than VGGNet (138M) which finished second. The big idea: instead of choosing ONE kernel size, use ALL kernel sizes IN PARALLEL at every layer. This lecture covers why this works, how 1×1 convolutions make it computationally feasible, and the full 22-layer GoogLeNet architecture.

---

## 1. The 5 Problems with Traditional (Plain) CNNs

Before InceptionNet, every CNN (LeNet, AlexNet, VGG) followed the same pattern:

```
Input → Conv(k₁, fixed kernel) → Conv(k₂) → ... → FC → Output
```

This single-path architecture has **5 fundamental problems** (from the class slides):

### Problem 1: Overfitting with Limited Data

More layers → more kernels → more trainable parameters → overfits small datasets.

VGG-16 has 138M parameters. Train it on 10,000 images → model memorizes the training set perfectly, fails on validation. The error curves diverge after just a few epochs.

### Problem 2: Computational Cost Explosion

Each layer with K kernels of size k×k operating on C input channels does `H × W × K × k × k × C` multiplications. Stacking deeper layers compounds this.

The slides reference:
- Model M1: 100M parameters, 5 months to train, 98% accuracy
- Model M2: 10M parameters, 1 month to train, 97.8% accuracy
- Production reality: 10× fewer parameters with almost the same accuracy is far better

You don't want GPT-4 to read a stop sign in a self-driving car — you want the cheapest model that hits accuracy.

### Problem 3: Fixed Kernel Size Choice

Why 3×3? Why 5×5? Why 7×7? Each kernel size captures a different scale of pattern:
- **1×1:** No spatial context — pure channel-mixing
- **3×3:** Small local context — fine details, edges
- **5×5:** Medium context — textures, object parts
- **7×7:** Large context — broader shapes, objects

A plain CNN forces you to **commit to one kernel size per layer**. But real visual features come in all sizes simultaneously — a road scene has both fine edges (3×3 captures) and large car silhouettes (7×7 captures).

### Problem 4: Number of Parameters

Beyond computational cost, parameters consume memory. A model with 200M parameters cannot fit on edge devices like the Raspberry Pi or the on-board computer of a Toyota Corolla. Self-driving cars need small models.

### Problem 5: Single Flow Path → Vanishing Gradients

A single-path 100-layer network has the same vanishing gradient problem AlexNet had — gradients flowing back through 100 multiplications can vanish exponentially. Skip connections (ResNet) solve this; auxiliary classifiers (Inception) solve this differently.

**The 6 issues from the slides as a checklist:**
1. Overfitting (limited data, many parameters)
2. Computational cost
3. Fixed-size kernels (only one choice per layer)
4. Number of parameters explosion
5. Single flow-path direction
6. Vanishing gradients in deep plain networks

---

## 2. The Inception Insight: Why Choose When You Can Have All?

### The motivating question

> "What kind of filter size do we need to take? 3×3, 5×5, 7×7, ..., anything that gives you better results?"

In a plain CNN you pick ONE. Wrong choice → poor features.

### The Inception answer

> "Use MULTIPLE shape kernels at the SAME LEVEL." → Multi-way path

Run 1×1, 3×3, 5×5 AND MaxPool **in parallel** on the same input. Concatenate the outputs along the channel dimension. The network now sees the input at multiple scales simultaneously, and learns which scale matters where.

```
                            ┌─── 1×1 conv ────┐
input (28, 28, 192) ───────►├─── 3×3 conv ────┤───► concatenate ──► output
                            ├─── 5×5 conv ────┤        (28, 28, all channels)
                            └─── 3×3 maxpool ─┘
```

### Why "Inception"?

Two reasons:
1. **From the slides:** Reference to the 2010 film *Inception* — "a network within a network within a network" — each Inception module is a mini-multi-path network, and the full GoogLeNet stacks many of these.
2. **Network in Network (Lin et al. 2013):** GoogLeNet was inspired by this earlier paper. "Going deeper with convolutions" (the InceptionNet paper title) hints at depth THROUGH width — each module embeds a small parallel network inside the bigger one.

### The constraint: outputs must match in spatial size

For concatenation to work, all 4 branch outputs must have the **same height and width** (only channel count differs). This is achieved by:
- All convs use `padding='same'` and `stride=1`
- MaxPool uses `pool_size=3, stride=1, padding='same'` (NOT the usual stride=2)

After concatenation, all branches stack along the channel axis:
```
1×1 branch:  (28, 28, 64)
3×3 branch:  (28, 28, 128)
5×5 branch:  (28, 28, 32)
MaxPool→1×1: (28, 28, 32)
                 ↓ concat axis=-1
Output:      (28, 28, 64+128+32+32) = (28, 28, 256)
```

---

## 3. The Naive Inception Module — and Why It Fails

The first idea: just run 1×1, 3×3, 5×5, MaxPool on the input directly.

```
Input: (28, 28, 192)
├── Conv 1×1, 64 filters    → (28, 28, 64)
├── Conv 3×3, 128 filters   → (28, 28, 128)    ← compute on 192-channel input!
├── Conv 5×5, 32 filters    → (28, 28, 32)     ← compute on 192-channel input!
└── MaxPool 3×3             → (28, 28, 192)    ← preserves all 192 channels!
                             ↓
Concatenate: (28, 28, 64+128+32+192) = (28, 28, 416)
```

**The computational disaster:**

For just the 5×5 branch:
```
Compute = (output positions) × (filters) × (kernel × input channels)
        = (28 × 28) × 32 × (5 × 5 × 192)
        = 784 × 32 × 4800
        = ~120 million multiplications  ← FOR ONE BRANCH AT ONE LAYER!
```

The slides explicitly show this calculation: **120 million computations for a single 5×5 conv branch**. Stack many Inception modules → billions of multiplications. Infeasible.

Also the channel count grows unboundedly: every Inception module adds the input channels back via MaxPool, plus all the new conv branch outputs. The network gets fatter and fatter.

### The two problems with naive Inception:
1. **5×5 convolution on a 192-channel input is enormous** — too much compute
2. **MaxPool preserves all input channels** — output gets unboundedly wide

---

## 4. The Solution: 1×1 Convolutions as Dimensionality Reduction

This is **the genius of InceptionNet**. A 1×1 convolution is "computationally cheap" because it has no spatial extent — but it can dramatically reduce the channel count before the expensive operations.

### What a 1×1 conv actually does

A 1×1 conv with N filters on a (H, W, C) input produces a (H, W, N) output. Each output pixel is a weighted sum of the C input channels at the SAME spatial position. It's effectively a per-pixel linear layer that mixes channels.

**Why this is powerful:**
- `(H, W, 192)` → 1×1 conv with 16 filters → `(H, W, 16)` ← **12× fewer channels!**
- Then run the expensive 5×5 conv on only 16 channels instead of 192.

### The math from the slides

**Without 1×1 reduction:**
```
Input:  (28, 28, 192)
Conv:   5×5, 32 filters, padding='same'
Output: (28, 28, 32)
Compute: (5×5×192) × (28×28×32) = 4,800 × 25,088 = 120,422,400 ≈ 120M
```

**With 1×1 reduction first:**
```
Input:    (28, 28, 192)
Step 1:   1×1 conv, 16 filters    → (28, 28, 16)
          Compute: (1×1×192) × (28×28×16) = 192 × 12,544 ≈ 2.4M
Step 2:   5×5 conv, 32 filters    → (28, 28, 32)
          Compute: (5×5×16) × (28×28×32) = 400 × 25,088 ≈ 10M
          
Total compute: 2.4M + 10M = 12.4M  ← 10× reduction vs 120M!
```

**Slide quote:** "10 times reduction in compute, almost same accuracy."

### Why does reducing channels work?

You might think: "If you go from 192 channels to 16, you're throwing away information!" But:
1. The 192 channels are highly redundant — many filters detect similar patterns
2. The 1×1 conv LEARNS the best linear combination of 192 channels into 16 — it picks the most useful 16-dimensional projection
3. The 5×5 conv then operates on this distilled representation

**Analogy:** Instead of summarizing a 192-page document by reading every page, you first hire an editor (the 1×1 conv) to write a 16-page summary, then a critic (the 5×5 conv) reads the summary. The critic's job is faster AND the editor learned to keep the important parts.

---

## 5. The Full Inception Module — Final Design

```
                                       Input: (H, W, C_in)
                                              │
        ┌─────────────────────┬───────────────┼─────────────────┬──────────────────────┐
        │                     │                                 │                      │
        │                     │                                 │                      │
   [1×1 conv, f1]      [1×1 conv, f2_r]                  [1×1 conv, f3_r]      [3×3 MaxPool, s=1]
   (branch 1)          (reduce 3×3)                      (reduce 5×5)          (preserve spatial)
        │                     │                                 │                      │
        │              [3×3 conv, f2]                    [5×5 conv, f3]          [1×1 conv, f_pool]
        │              (process)                          (process)              (project pool output)
        │                     │                                 │                      │
        └─────────────────────┴───────────────┬─────────────────┴──────────────────────┘
                                              │
                                       concatenate axis=-1
                                              │
                                       Output: (H, W, f1 + f2 + f3 + f_pool)
```

### Keras implementation (from the class notebook)

```python
def inception_module(x, filters_1x1, filters_3x3_reduce, filters_3x3,
                       filters_5x5_reduce, filters_5x5, filters_pool_proj):
    # Branch 1: pure 1×1 conv
    conv_1x1 = layers.Conv2D(filters_1x1, (1, 1), padding='same', activation='relu')(x)
    
    # Branch 2: 1×1 reduce → 3×3 process
    conv_3x3 = layers.Conv2D(filters_3x3_reduce, (1, 1), padding='same', activation='relu')(x)
    conv_3x3 = layers.Conv2D(filters_3x3, (3, 3), padding='same', activation='relu')(conv_3x3)
    
    # Branch 3: 1×1 reduce → 5×5 process
    conv_5x5 = layers.Conv2D(filters_5x5_reduce, (1, 1), padding='same', activation='relu')(x)
    conv_5x5 = layers.Conv2D(filters_5x5, (5, 5), padding='same', activation='relu')(conv_5x5)
    
    # Branch 4: 3×3 maxpool → 1×1 project
    pool_proj = layers.MaxPooling2D((3, 3), strides=(1, 1), padding='same')(x)
    pool_proj = layers.Conv2D(filters_pool_proj, (1, 1), padding='same', activation='relu')(pool_proj)
    
    # Concatenate all 4 branches along channels
    output = layers.concatenate([conv_1x1, conv_3x3, conv_5x5, pool_proj], axis=-1)
    return output
```

### Why the MaxPool branch matters

MaxPool captures the strongest activation in a 3×3 region — a different kind of feature than convolution. Including it means the Inception module learns BOTH learned features (conv branches) and translation-invariant peak features (pool branch).

### The 6 hyperparameters per Inception module

For Inception 3a (first module in GoogLeNet):
- `filters_1x1=64`
- `filters_3x3_reduce=96, filters_3x3=128`
- `filters_5x5_reduce=16, filters_5x5=32`
- `filters_pool_proj=32`

Output channels: `64 + 128 + 32 + 32 = 256`. These specific numbers come from the paper's careful hand-tuning — there's no universal recipe.

---

## 6. Auxiliary Classifiers — Solving Vanishing Gradients Differently

GoogLeNet is 22 layers deep. Without skip connections (those came a year later in ResNet), gradients can still vanish. GoogLeNet's solution: **inject intermediate supervision** at two points in the network.

### What an auxiliary classifier is

A small classification head attached partway through the network. It tries to predict the final answer using only the features available at its location.

```python
def auxiliary_classifier(x, num_classes):
    aux = layers.AveragePooling2D((5, 5), strides=(3, 3))(x)
    aux = layers.Conv2D(128, (1, 1), padding='same', activation='relu')(aux)
    aux = layers.Flatten()(aux)
    aux = layers.Dense(1024, activation='relu')(aux)
    aux = layers.Dropout(0.7)(aux)
    aux = layers.Dense(num_classes, activation='softmax')(aux)
    return aux
```

### How they're used during training

The total loss is a **weighted average of three losses** (paper: 0.3 weight for each auxiliary, 1.0 for main):
```
Total_loss = 1.0 × main_loss + 0.3 × aux1_loss + 0.3 × aux2_loss
```

This means:
1. Backprop computes gradients from THREE places (main output, aux1, aux2)
2. Earlier layers get direct gradient signal from aux1 and aux2 — no vanishing
3. The intermediate features are forced to be classifier-friendly, not just feed-forward features

### Where they attach in GoogLeNet

- **Auxiliary 1:** After Inception 4a (middle of the network)
- **Auxiliary 2:** After Inception 4d (later, but still before the final stages)

### Inference: drop the auxiliaries

At test time, only the main output is used. The auxiliaries are training-only — they exist purely to improve gradient flow during optimization.

**From the slides:** "Only used during training phase."

---

## 7. The Full GoogLeNet Architecture (22 Layers, 6.8M Parameters)

```
Input: (224, 224, 3)
   │
[Stem — initial convs]
Conv(64, 7×7, stride=2, same)  → (112, 112, 64)
MaxPool(3×3, stride=2, same)    → (56, 56, 64)
Conv(192, 3×3, same)            → (56, 56, 192)
MaxPool(3×3, stride=2, same)    → (28, 28, 192)
   │
[Inception 3a, 3b]
Inception(64, 96, 128, 16, 32, 32)   → (28, 28, 256)
Inception(128, 128, 192, 32, 96, 64) → (28, 28, 480)
MaxPool(3×3, stride=2)               → (14, 14, 480)
   │
[Inception 4a–4e]
Inception(192, 96, 208, 16, 48, 64)  → (14, 14, 512)  ← AUX 1 here
Inception(160, 112, 224, 24, 64, 64) → (14, 14, 512)
Inception(128, 128, 256, 24, 64, 64) → (14, 14, 512)
Inception(112, 144, 288, 32, 64, 64) → (14, 14, 528)  ← AUX 2 here
Inception(256, 160, 320, 32, 128, 128)→ (14, 14, 832)
MaxPool(3×3, stride=2)                → (7, 7, 832)
   │
[Inception 5a, 5b]
Inception(256, 160, 320, 32, 128, 128) → (7, 7, 832)
Inception(384, 192, 384, 48, 128, 128) → (7, 7, 1024)
   │
[Head]
GlobalAveragePooling2D → (1024,)
Dropout(0.4)
Dense(num_classes, softmax)
```

### Why so few parameters? (6.8M vs VGG's 138M)

1. **GAP instead of Flatten+Dense:** GAP replaces FC layers. VGG's three Dense layers had ~123M params; GoogLeNet has zero "wasted" FC params.
2. **1×1 dimensionality reduction:** Every expensive 3×3/5×5 conv operates on a reduced channel space.
3. **Bottleneck design throughout:** Channels grow gradually (64→192→256→480→512→528→832→1024) instead of jumping to 4096 like VGG's FC.

---

## 8. InceptionNet vs ResNet — Two Different Solutions to the Same Problems

| Aspect | InceptionNet (2014) | ResNet (2015) |
|--------|-------------------|---------------|
| **Approach to depth** | Width (parallel branches per layer) | Depth (skip connections) |
| **Solves vanishing gradient via** | Auxiliary classifiers (intermediate supervision) | Skip connections (gradient path with +1) |
| **Solves compute cost via** | 1×1 dimensionality reduction inside modules | 1×1 bottleneck inside residual blocks |
| **Parameter efficiency** | 6.8M params (excellent) | 25M params (ResNet-50, still excellent) |
| **Top-5 ImageNet error** | 6.67% (2014 winner) | 3.57% (2015 winner — better) |
| **Block type** | Inception module (parallel) | Residual block (sequential + skip) |
| **Easier to implement** | No (many hyperparameters per module) | Yes (uniform block structure) |
| **Easier to scale deeper** | No (each module has fixed design) | Yes (just add more blocks) |
| **Used in modern architectures** | Yes (Inception-ResNet, NASNet) | Yes (everywhere — ViT, MobileNet, etc.) |

**The convergence:** Modern architectures combine BOTH ideas. **Inception-ResNet** (2016) puts skip connections around Inception modules. **EfficientNet** uses depthwise separable convs (a generalization of 1×1 reduction) with skip connections.

---

## 9. The 1×1 Convolution — The Hero of This Lecture

The 1×1 conv appears in 3 critical places in modern CNNs. Understanding it deeply matters:

### Use 1: Dimensionality reduction (InceptionNet)
Reduce 192 channels → 16 channels before expensive 5×5 conv.

### Use 2: Bottleneck design (ResNet-50)
1×1 reduce → 3×3 process → 1×1 expand. The 1×1 layers wrap the expensive 3×3 like a bottleneck.

### Use 3: Channel-wise feature combination
A 1×1 conv with N filters is mathematically equivalent to a fully-connected layer applied per-pixel. It lets the network learn channel-wise feature mixing without changing spatial structure.

### What 1×1 conv is NOT
- It's NOT just "downsampling" — it changes the number of channels, but spatial size stays the same
- It's NOT a spatial filter — it has no neighborhood (size 1×1 means only one pixel)
- It's NOT cheap when channel count is high — `1×1×C×N` parameters; for C=2048, N=512 that's 1M+ params per layer

---

## 10. Self-Driving Car Applications of Inception

### Use case 1: Multi-scale object detection patches
A pedestrian can appear as a small distant figure (needs fine 3×3 features) or a large nearby figure (needs 7×7 features). A single Inception module processes both scales **in the same forward pass**. ResNet would need separate models or feature pyramids.

### Use case 2: Traffic sign recognition with varied sign sizes
Stop signs viewed from 50 meters away are tiny (10×10 pixels in the input). At 5 meters, they're huge (200×200 pixels). Inception's multi-scale parallel paths handle this scale variation natively.

### Use case 3: Embedded deployment (Raspberry Pi, NVIDIA Jetson Nano)
6.8M parameters fits in 27MB of memory. ResNet-50 (25M params, 100MB) does NOT fit comfortably on a Jetson Nano. For low-power edge deployments, Inception variants (or MobileNet) win.

### Use case 4: Real-time inference latency
The parallel branches in Inception **can be executed in parallel on a GPU**. Each branch runs on a separate CUDA stream. Sequential ResNet blocks must execute in order. Result: same wall-clock latency for similar accuracy.

### Use case 5: Combining lane-level and scene-level features
Lane markings are fine-grained (3×3 captures them). Scene type (highway vs. city) is coarse-grained (7×7 needed). An Inception backbone in `backbone_v4` extracts both feature scales simultaneously and routes them to different downstream heads (lane detector, scene classifier).

### Pipeline progression
- `backbone_v1.py` (L5): Custom 4-block CNN, ~100K params
- `backbone_v2.py` (L8): VGG16 transfer learning, ~14M trainable
- `backbone_v3.py` (L9): ResNet50 transfer learning, ~25M params
- **`backbone_v4.py` (this lecture): InceptionV3 transfer learning, ~24M params — the multi-scale backbone**
