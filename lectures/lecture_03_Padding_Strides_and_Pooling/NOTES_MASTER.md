# Lecture 3: Padding, Strides & Pooling
### Master Notes

---

## 1. The Problem That Padding Solves

**Recall from Lecture 2:** Applying a 3×3 kernel to a 6×6 image gives a 4×4 output — spatial dimensions shrink by `k−1` in each direction. Stack 10 such layers and a 32×32 image collapses to 14×14. Stack 30 layers and you're down to a single pixel. The spatial information is gone before the network has learned anything meaningful.

There is a second, subtler problem: **border pixels are underrepresented**. When the kernel slides across a 6×6 image, the centre pixel participates in all `(n−k+1)²` output positions. But the corner pixel participates in only **one** output position. In a deep network this creates a systematic bias — features near the edges of the image are learned from far less data than features in the centre.

**Padding** is the fix: add extra rows and columns around the image before convolution. The kernel can now centre itself on the original border pixels without going out of bounds, giving every pixel equal representation.

```
Original 4×4 image        Padded with 1 zero row/col on each side (6×6):
┌───┬───┬───┬───┐         ┌───┬───┬───┬───┬───┬───┐
│ A │ B │ C │ D │         │ 0 │ 0 │ 0 │ 0 │ 0 │ 0 │
├───┼───┼───┼───┤         ├───┼───┼───┼───┼───┼───┤
│ E │ F │ G │ H │         │ 0 │ A │ B │ C │ D │ 0 │
├───┼───┼───┼───┤  →      ├───┼───┼───┼───┼───┼───┤
│ I │ J │ K │ L │         │ 0 │ E │ F │ G │ H │ 0 │
├───┼───┼───┼───┤         ├───┼───┼───┼───┼───┼───┤
│ M │ N │ O │ P │         │ 0 │ I │ J │ K │ L │ 0 │
└───┴───┴───┴───┘         ├───┼───┼───┼───┼───┼───┤
                          │ 0 │ M │ N │ O │ P │ 0 │
                          ├───┼───┼───┼───┼───┼───┤
                          │ 0 │ 0 │ 0 │ 0 │ 0 │ 0 │
                          └───┴───┴───┴───┴───┴───┘
```

With 1 pixel of zero-padding and a 3×3 kernel, a 4×4 input now gives a 4×4 output — size preserved.

---

## 2. Types of Padding

### Valid Padding (no padding)
No extra pixels added. Output is strictly smaller than input.
- Formula: `output = n − k + 1`
- Use when: you intentionally want the output to shrink (e.g., in older architectures)
- Also called `VALID` in TensorFlow, `padding=0` in PyTorch

### Same Padding (preserve spatial size)
Enough zeros are added so that output size = input size (for stride=1).
- For a k×k kernel: add `p = (k−1)/2` pixels of padding on each side
- For k=3: p=1. For k=5: p=2. For k=7: p=3.
- Use when: you want spatial dimensions to stay constant through many conv layers
- Also called `SAME` in TensorFlow, `padding='same'` in PyTorch

### Full Padding (maximum padding)
The kernel starts at a position where only one input pixel is covered. Rarely used in practice.
- Adds `k−1` pixels of padding on each side
- Output is larger than input: `n + k − 1`
- Use when: you need full correlation (signal processing contexts)

### Padding Types (what to pad with)
- **Zero padding** — most common; pad with 0s. Works well because gradients don't flow through padding
- **Reflect padding** — mirror the border values. Better for tasks where border artefacts matter (style transfer, segmentation)
- **Replicate padding** — repeat the edge pixel. Used in some image restoration tasks

---

## 3. The Complete Output Size Formula

With padding `p` and stride `s`:

```
output = floor((n + 2p − k) / s) + 1
```

Where:
- `n` = input size (assume square)
- `k` = kernel size
- `p` = padding (same on all sides)
- `s` = stride

**Verify special cases:**

| Padding | Stride | Formula | Result (for n=6, k=3) |
|---------|--------|---------|----------------------|
| p=0 (valid) | s=1 | (6+0−3)/1+1 | 4 |
| p=1 (same) | s=1 | (6+2−3)/1+1 | 6 (same as input) |
| p=0 | s=2 | (6+0−3)/2+1 | 2 |
| p=1 | s=2 | (6+2−3)/2+1 | 3 |

---

## 4. Strides — Controlled Subsampling

**Intuition: the camera pan analogy.**
When scanning a photograph, you can move the camera one millimetre at a time (stride=1, very detailed) or five millimetres at a time (stride=5, faster but you miss fine detail). Stride controls how far the kernel jumps after each position.

Stride = 1: kernel moves one pixel at a time → dense output, small reduction in size.
Stride = 2: kernel jumps two pixels at a time → output is roughly half the spatial size.

**Why use stride > 1?**

1. **Computational efficiency.** A 224×224 image with stride=1 produces ~50,000 positions per kernel pass. With stride=2, that's ~12,500 — 4× fewer computations.

2. **Downsampling without pooling.** In modern architectures like ResNet, strided convolutions replace max pooling layers. A stride=2 conv learns what to downsample (it's a learned operation), while max pooling always takes the maximum (a fixed rule).

3. **Reducing memory.** Smaller feature maps require less GPU RAM during training.

**What strides lose:** When stride > 1, the kernel skips positions. Information between those positions is never seen at that layer — it's gone. This is a deliberate trade-off: you accept some information loss in exchange for speed and reduced dimensionality.

**Strides in the brain:** Different neurons in V1 have overlapping but offset receptive fields. The spacing between their receptive field centres is analogous to stride — the "step size" between adjacent processing units.

---

## 5. Pooling — Where Neuroscience and Engineering Meet

This is perhaps the most biologically motivated operation in the entire CNN architecture.

### The problem pooling solves: translation invariance

Suppose you train a cat classifier. In the training data, the cat's left eye is at pixel position (100, 150). During inference, a photo arrives where the cat has moved slightly — the eye is now at (102, 153). A pure convolution layer would produce a completely different activation pattern at those positions. The network might fail to recognise it as a cat.

**Translation invariance** means: "I don't care exactly WHERE in the image this feature appears, only WHETHER it appears." Pooling achieves this by summarising a neighbourhood into a single value.

### Max Pooling

A k×k max pooling operation replaces each k×k patch with its maximum value.

```
Input patch (2×2):        Max pooled output:
┌───┬───┐
│ 1 │ 3 │    →  max(1, 3, 2, 9) = 9
├───┼───┤
│ 2 │ 9 │
└───┴───┘
```

**Why max, not average?** Because max pooling asks: "was this feature **detected** anywhere in this neighbourhood?" A small max value means the feature was absent. A large max value means the feature was strongly present somewhere — the exact location within the neighbourhood is discarded.

This is precisely what a **complex cell** in V1 does (Hubel & Wiesel, 1959). A simple cell fires only when an oriented edge appears at a specific retinal position. A complex cell fires whenever an oriented edge appears **anywhere within a larger zone** — it is spatially invariant over a local neighbourhood. Max pooling IS the computational implementation of complex cell behaviour.

### Average Pooling

Replaces each patch with its average.

```
Input patch (2×2):        Average pooled output:
┌───┬───┐
│ 1 │ 3 │    →  avg(1, 3, 2, 9) = 3.75
├───┼───┤
│ 2 │ 9 │
└───┴───┘
```

Average pooling asks: "What was the average activation in this neighbourhood?" It's less aggressive than max pooling — it doesn't discard where the feature was, it smooths over the neighbourhood. Used more in: background texture analysis, GAP layers, attention mechanisms.

### When to use which:
| | Max Pooling | Average Pooling |
|---|---|---|
| Preserves | Strongest features | Distributed signal |
| Use for | Object detection, classification | Texture, backgrounds |
| Loses | Spatial precision | Peak activations |
| Common in | VGG, ResNet (older) | Global Average Pooling |

### Global Average Pooling (GAP)

A special case: pool the entire feature map down to a single number per channel. If you have a feature map of shape `(H, W, C)`, GAP produces shape `(C,)`.

Used in modern architectures (GoogleNet, ResNet v2) instead of flatten+fully-connected. Why it's better:
- Fewer parameters (no giant FC layer)
- Acts as a structural regularizer — forces each channel to represent one "concept"
- More interpretable — each number in the output directly corresponds to one filter's average response

---

## 6. The Receptive Field — Seeing More by Going Deeper

**Intuition:** A single neuron in layer 3 of a deep network doesn't just see a 3×3 patch — it sees the result of processing that came from a much larger region of the original image.

**Effective receptive field:** The region of the original image that influences a single output neuron's value.

For a stack of conv layers (all 3×3, stride=1, no padding):

| Layers | Receptive field |
|--------|----------------|
| 1 | 3×3 |
| 2 | 5×5 |
| 3 | 7×7 |
| N | (2N+1) × (2N+1) |

Each added layer expands the receptive field by 2 in each direction. By layer 10, each neuron is "looking at" a 21×21 region of the original image.

**Why this matters:** Early layers see local textures (edges, blobs). Middle layers see parts (eyes, wheels). Deep layers see whole objects (faces, cars). The receptive field growing through depth is exactly how the visual cortex hierarchy works: V1 (small receptive fields, local edges) → V2/V4 (medium, shapes) → IT cortex (large, whole objects).

Strides and pooling **accelerate** this receptive field growth: a stride=2 convolution doubles the receptive field step — equivalent to stacking 2 stride=1 layers but at half the computation.

---

## 7. The Feature Vector — Convolution's Final Output as an Embedding

After all the conv+pool layers, the output is a 3D tensor: `(H', W', C)` — a spatial grid of feature maps, each channel encoding the response of one learned filter. To pass this to a classifier, you flatten it into a 1D vector.

**This flat vector is the image's embedding.**

### What is an embedding?

An embedding is a dense vector that encodes semantic meaning. The key properties:
1. **Fixed length** regardless of input complexity
2. **Similar inputs → similar vectors** (nearby in vector space)
3. **Captures abstraction** — not pixel values, but "what this image means"

You've seen this concept if you've heard of word2vec: the word "king" is represented as a 300-dimensional vector, and `king − man + woman ≈ queen` in that space. Image embeddings work the same way.

### What the feature vector encodes

A well-trained CNN produces a feature vector where:
- A photo of a cat and a photo of another cat → vectors with small cosine distance
- A photo of a cat and a photo of a dog → slightly larger distance (both have fur, eyes, ears — some overlap)
- A photo of a cat and a photo of an airplane → very large distance (completely different features)

The classifier (final fully-connected layer + softmax) is just doing geometry in this embedding space — drawing a decision boundary between the vector clusters for different classes.

### Why this is profound for transfer learning

A CNN trained on ImageNet has learned to produce embeddings that encode: textures, shapes, object parts, object identities. When you transfer this CNN to a new task (e.g., classifying medical X-rays), the feature vectors it produces are already meaningful — you only need to retrain the final linear classifier, not the entire network. This is covered in depth in Lecture 16.

### Feature vector dimensions in real networks

| Network | Input | Feature vector (before classifier) |
|---------|-------|-----------------------------------|
| AlexNet | 224×224×3 | 4096 |
| VGG-16 | 224×224×3 | 4096 |
| ResNet-50 | 224×224×3 | 2048 |
| MobileNetV2 | 224×224×3 | 1280 |
| EfficientNet-B0 | 224×224×3 | 1280 |

A 2048-dimensional vector encodes everything the network "knows" about an image in 2048 numbers. The original image had 224×224×3 = 150,528 numbers. The embedding is an extreme compression — but unlike JPEG compression, this compression **preserves semantic meaning** and discards irrelevant pixel noise.

### Connection to self-driving cars

In a perception pipeline:
1. Frame arrives from dashcam (224×224×3)
2. CNN encoder produces a 2048-dim feature vector for that frame
3. The classifier reads this vector and outputs: "pedestrian detected at high confidence"
4. The temporal module compares feature vectors across frames to detect motion and track objects

The feature vector is the interface between raw pixel processing and high-level reasoning.

---

## 8. The Full Architecture Picture

By end of Lecture 3, you can describe a complete CNN mathematically:

```
Input image: (H, W, 3)
    ↓  Conv layer (k=3, p=1, s=1, C1 filters)       → (H, W, C1)       [same padding: size preserved]
    ↓  ReLU activation                                → (H, W, C1)
    ↓  Max pool (2×2, s=2)                            → (H/2, W/2, C1)   [size halved]
    ↓  Conv layer (k=3, p=1, s=1, C2 filters)        → (H/2, W/2, C2)
    ↓  ReLU activation
    ↓  Max pool (2×2, s=2)                            → (H/4, W/4, C2)
    ↓  Conv layer (k=3, p=1, s=1, C3 filters)        → (H/4, W/4, C3)
    ↓  Global Average Pooling                         → (C3,)            [flat vector, one value per channel]
    ↓  Fully-connected layer                          → (num_classes,)
    ↓  Softmax                                        → class probabilities
```

Every concept from Lectures 1–3 is in this diagram:
- Grayscale/BGR loading (Lecture 1)
- Kernels and convolution (Lecture 2)
- Padding, strides, pooling, feature vector (Lecture 3)

---

## Summary Table

| Concept | Key Point |
|---------|-----------|
| Valid padding | No padding; output shrinks by k−1 per dimension |
| Same padding | Pad by (k−1)/2; output = input size (stride=1) |
| Full padding | Pad by k−1; output grows; rare in practice |
| Stride 1 | Dense sliding; output = (n+2p−k)/1+1 |
| Stride 2 | Skip positions; output ≈ half size; faster |
| General formula | `floor((n + 2p − k) / s) + 1` |
| Max pooling | Take max in each patch; encodes "was feature present?" |
| Avg pooling | Take mean in each patch; encodes average activation |
| Global Avg Pool | Entire feature map → one value per channel |
| Complex cells | Hubel & Wiesel's neurons with spatial invariance = max pooling in biology |
| Receptive field | Region of input that influences one output neuron; grows with depth |
| Feature vector | 1D embedding after flattening; encodes semantic meaning; similar images → similar vectors |
| Transfer learning | Pre-trained feature vectors work across domains; only retrain classifier |
