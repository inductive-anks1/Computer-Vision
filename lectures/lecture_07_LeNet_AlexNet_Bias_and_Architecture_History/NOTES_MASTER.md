# Lecture 7 — LeNet, AlexNet, Bias in CNN, and Architecture History: Master Notes

> This lecture is a pivotal one. LeNet (1998) and AlexNet (2012) are the two architectures that defined modern deep learning. Every architecture you study after this — VGG, ResNet, MobileNet — is a refinement of the ideas introduced here. Study these two in detail.

---

## 1. The Role and Importance of Bias in CNN

### What is bias?

Every layer in a neural network computes `output = activation(W·x + b)`. The `b` is the bias. In a Conv2D layer:

```
output[i, j] = activation( Σ patch[i,j,c,k] × kernel[c,k] + bias[k] )
                            over all channels c, kernel positions k
```

**One bias value per filter.** If you have 32 filters in a Conv2D, you have exactly 32 bias values — one for each output channel.

### Why does bias matter?

**Without bias (all activations through the origin):**
Every linear function `W·x` passes through the origin. If all your input pixels are 0 (a black image), the output is also 0 — no matter how large the weights are. This is the mathematical constraint without bias: the decision boundary is forced to pass through the origin.

**With bias:**
The bias shifts the activation threshold. The neuron activates when `W·x > -b`, not just when `W·x > 0`. This lets the network learn "a particular pattern needs to be present (high bias = easy to activate) vs. this pattern must be very strong before I fire (low or negative bias)."

### Bias in the parameter count formula

From Lecture 4: `N_filters × (k × k × C_in + 1)` — the `+1` is the bias.

```
Conv2D(32, 3×3) on RGB (C_in=3):
  Weights: 32 × (3×3×3) = 288
  Biases:  32 × 1        = 32
  Total:   320  ← bias accounts for 10% of this layer
```

For deeper layers, bias becomes a smaller fraction of total parameters (the weights grow as C_in grows, but biases remain = N_filters).

### Bias = false

You can set `use_bias=False` in Keras:
```python
layers.Conv2D(32, (3,3), use_bias=False)
```
This is done when BatchNormalization follows immediately. BatchNorm has its own shift parameter β that acts like a learned bias — having both is redundant. This is a common optimization in modern architectures (ResNet, EfficientNet all do this).

---

## 2. History of Popular CNN Architectures — The Timeline

```
1998  LeNet-5           LeCun      Parameters: ~60K    Top-5 error: N/A (MNIST digits)
2012  AlexNet           Krizhevsky Parameters: ~60M    Top-5 error: 15.3%
2014  VGGNet-16         Simonyan   Parameters: ~138M   Top-5 error: 7.3%
2014  GoogLeNet         Szegedy    Parameters: ~6.8M   Top-5 error: 6.7%
2015  ResNet-152        He         Parameters: ~60M    Top-5 error: 3.57%
2016  DenseNet          Huang      Parameters: ~25M    Top-5 error: 5.29%
2017  MobileNet         Howard     Parameters: ~4.2M   Top-5 error: 14.0% (mobile-first)
2018  EfficientNet-B7   Tan        Parameters: ~66M    Top-5 error: 2.9%
2020  Vision Transformer (ViT) Dosovitskiy — patches as tokens, no convolution
```

**Key insight from the timeline:**

The story is NOT "more parameters = better accuracy." GoogLeNet (6.8M) beat VGGNet (138M) with 20× fewer parameters in the same year. ResNet (60M) crushed everything. The narrative is about **architecture intelligence** — how you use parameters, not how many you have.

**Why AlexNet was the turning point:**
Before 2012, the best ILSVRC models used hand-crafted features (SIFT, HOG). AlexNet's 10 percentage point win with a CNN trained end-to-end on GPUs proved that learned features beat hand-crafted ones. Every CV team immediately switched to deep learning.

---

## 3. ImageNet — Deeper Understanding

### ILSVRC (ImageNet Large Scale Visual Recognition Challenge)

- Annual competition from 2010 to 2017
- Training: 1.2M images, 1,000 classes
- Validation: 50,000 images (50 per class)
- Test: 100,000 images (labels unreleased)

### The 1,000-class taxonomy

ImageNet uses **WordNet synsets** — each class is a precise linguistic concept, not just a word:
- Not just "dog" — 118 specific dog breeds (Labrador, Beagle, Samoyed, etc.)
- Not just "car" — race car, convertible, jeep, minivan, tow truck, sports car each separately
- Includes abstract categories: "cliff", "promontory", "sandbar"

### Top-1 vs Top-5 error

**Top-1 error:** The single most confident prediction is wrong.
**Top-5 error:** The true label is NOT in the model's 5 most confident predictions.

ILSVRC officially reports top-5 because with 1,000 similar classes (many dog breeds), a model that says "Golden Retriever" when the true class is "Labrador" is making a reasonable mistake. Top-5 forgives these boundary cases.

**Modern models:**
- AlexNet 2012: 15.3% top-5 error
- Human: ~5.1% top-5 error
- ResNet 2015: 3.57% top-5 error (superhuman)
- EfficientNet: 2.9% top-5 error

### Why ImageNet matters for self-driving

A model that can distinguish 118 dog breeds has learned to detect extremely subtle visual differences in fur texture, ear shape, and body proportions. These same low-level features (edges, textures, shapes) are exactly what a self-driving backbone needs to detect road markings, car types, and pedestrian postures.

---

## 4. LeNet-5 — Complete Architecture Analysis

### Origin
**Paper:** "Gradient-Based Learning Applied to Document Recognition" — LeCun, Bottou, Bengio, Haffner (1998)
**Task:** Recognize handwritten digits (0–9) — the USPS zip code reading system
**Input:** 32×32×1 grayscale image

### Layer-by-Layer Breakdown

```
Input:    (32, 32, 1) — grayscale handwritten digit

Layer C1: Conv2D(6, 5×5, activation='tanh')
  Output: (28, 28, 6)
  Params: 6 × (5×5×1 + 1) = 6 × 26 = 156
  Note:   No padding. 6 filters, each looking for a different stroke pattern.

Layer S2: AvgPool(2×2, stride=2)
  Output: (14, 14, 6)
  Params: 0  (pooling has no weights)
  Note:   Original paper uses a trainable weighted average — we simplify to AvgPool.

Layer C3: Conv2D(16, 5×5, activation='tanh')
  Output: (10, 10, 16)
  Params: 16 × (5×5×6 + 1) = 16 × 151 = 2,416
  Note:   Each of the 16 filters combines information from all 6 input channels.
           Some filters connect to only 3 channels (sparse connection in original paper).

Layer S4: AvgPool(2×2, stride=2)
  Output: (5, 5, 16)
  Params: 0

Layer C5: Conv2D(120, 5×5, activation='tanh')
  Output: (1, 1, 120)  ← spatial dimensions collapse to 1×1!
  Params: 120 × (5×5×16 + 1) = 120 × 401 = 48,120
  Note:   This is mathematically equivalent to a Dense(120) layer.
           When spatial dimensions reach 5×5 and kernel is 5×5, you get a single value per filter.
           This is where the spatial information is fully collapsed into a vector.

Layer F6: Dense(84, activation='tanh')
  Params: (120 + 1) × 84 = 10,164
  Note:   84 chosen because it matches the number of bits needed to encode the ASCII character set.
           Historical artifact — LeCun was building it for character recognition.

Output:   Dense(10, activation='softmax')  [or RBF in original]
  Params: (84 + 1) × 10 = 850
```

### Parameter Count Summary

| Layer | Type | Output Shape | Parameters |
|-------|------|-------------|-----------|
| C1 | Conv2D(6, 5×5) | (28, 28, 6) | 156 |
| S2 | AvgPool(2×2) | (14, 14, 6) | 0 |
| C3 | Conv2D(16, 5×5) | (10, 10, 16) | 2,416 |
| S4 | AvgPool(2×2) | (5, 5, 16) | 0 |
| C5 | Conv2D(120, 5×5) | (1, 1, 120) | 48,120 |
| F6 | Dense(84) | 84 | 10,164 |
| Out | Dense(10) | 10 | 850 |
| **Total** | | | **~61,706** |

### Keras Implementation

```python
lenet = models.Sequential([
    layers.Conv2D(6, (5,5), activation='tanh', input_shape=(32, 32, 1), padding='valid'),
    layers.AveragePooling2D(pool_size=(2,2), strides=2),
    layers.Conv2D(16, (5,5), activation='tanh', padding='valid'),
    layers.AveragePooling2D(pool_size=(2,2), strides=2),
    layers.Conv2D(120, (5,5), activation='tanh', padding='valid'),
    layers.Flatten(),     # (1, 1, 120) → 120-vector
    layers.Dense(84, activation='tanh'),
    layers.Dense(10, activation='softmax'),
])
```

### LeNet's Innovations (What Was New in 1998)

1. **Weight sharing via convolution:** Before LeNet, each pixel connected to each hidden neuron independently (fully connected). LeNet proved that sharing weights (the same kernel applied everywhere) dramatically reduces parameters and improves generalization.

2. **Hierarchical feature learning:** C1 detects edges → C3 detects strokes → C5 detects digit parts → F6/Output classifies. This explicit hierarchy is the blueprint for every CNN since.

3. **End-to-end learning:** The entire system — from raw pixels to class probabilities — is trained jointly with gradient descent. No hand-crafted features.

4. **Pooling for spatial invariance:** S2 and S4 make the system robust to slight position shifts of the digit on the page.

### Why Tanh, Not ReLU?

In 1998, ReLU was not yet the standard activation. Tanh was used because it's zero-centered (outputs in [-1, 1]), which was thought to help gradient flow. The vanishing gradient problem existed but wasn't fully understood yet. AlexNet's 2012 contribution of using ReLU instead of tanh was one of its key practical improvements.

---

## 5. AlexNet — Complete Architecture Analysis

### Origin
**Paper:** "ImageNet Classification with Deep Convolutional Neural Networks" — Krizhevsky, Sutskever, Hinton (2012)
**Task:** ILSVRC 2012 — 1,000-class classification of 1.2M images
**Input:** 224×224×3 RGB image

### The Historical Context

Before AlexNet, the best ImageNet error was ~26%. AlexNet hit 15.3% — a 10+ percentage point jump in a single year. The entire world took notice. Every university CV lab and every tech company immediately pivoted to deep learning.

### Layer-by-Layer Breakdown

```
Input:    (224, 224, 3) — RGB image, resized from variable-size ImageNet photos

Layer Conv1: Conv2D(96, 11×11, stride=4, padding='valid')
  Output: (55, 55, 96)       formula: floor((224-11)/4) + 1 = 55
  MaxPool: 3×3, stride=2 → (27, 27, 96)
  Params: 96 × (11×11×3 + 1) = 96 × 364 = 34,944
  Activation: ReLU
  Note: LARGE 11×11 kernels in first layer — AlexNet was designed for 224×224 images.
        The large kernel captures broad texture and colour patterns.
        Stride=4 aggressively reduces spatial size to manage computation.

Layer Conv2: Conv2D(256, 5×5, padding='same')
  Output: (27, 27, 256)
  MaxPool: 3×3, stride=2 → (13, 13, 256)
  Params: 256 × (5×5×96 + 1) = 256 × 2,401 = 614,656
  Activation: ReLU
  Note: 5×5 kernels — still detecting mid-level features (textures, blobs).

Layer Conv3: Conv2D(384, 3×3, padding='same')
  Output: (13, 13, 384)
  Params: 384 × (3×3×256 + 1) = 384 × 2,305 = 885,120
  Activation: ReLU
  Note: First 3×3 kernel layer. No pooling after this layer.

Layer Conv4: Conv2D(384, 3×3, padding='same')
  Output: (13, 13, 384)
  Params: 384 × (3×3×384 + 1) = 384 × 3,457 = 1,327,488
  Activation: ReLU

Layer Conv5: Conv2D(256, 3×3, padding='same')
  Output: (13, 13, 256)
  MaxPool: 3×3, stride=2 → (6, 6, 256)
  Params: 256 × (3×3×384 + 1) = 256 × 3,457 = 885,120

Flatten: 6×6×256 = 9,216

Layer FC6: Dense(4096)
  Params: (9216 + 1) × 4096 = 37,752,832
  Activation: ReLU + Dropout(0.5)
  Note: This single layer has MORE parameters than the entire LeNet-5!

Layer FC7: Dense(4096)
  Params: (4096 + 1) × 4096 = 16,781,312
  Activation: ReLU + Dropout(0.5)

Layer FC8: Dense(1000, softmax)
  Params: (4096 + 1) × 1000 = 4,097,000
```

### Parameter Count Summary

| Layer | Type | Output Shape | Parameters |
|-------|------|-------------|-----------|
| Conv1 + Pool | Conv(96, 11×11, s=4) | 27, 27, 96 | 34,944 |
| Conv2 + Pool | Conv(256, 5×5) | 13, 13, 256 | 614,656 |
| Conv3 | Conv(384, 3×3) | 13, 13, 384 | 885,120 |
| Conv4 | Conv(384, 3×3) | 13, 13, 384 | 1,327,488 |
| Conv5 + Pool | Conv(256, 3×3) | 6, 6, 256 | 885,120 |
| FC6 + Dropout | Dense(4096) | 4096 | 37,752,832 |
| FC7 + Dropout | Dense(4096) | 4096 | 16,781,312 |
| FC8 | Dense(1000) | 1000 | 4,097,000 |
| **Total** | | | **~62.4M** |

**Critical observation:** FC6 alone (37.7M params) has more parameters than the entire convolutional stack. This is why modern architectures replace Flatten+Dense with GlobalAveragePooling — GAP eliminates the FC bottleneck entirely.

### Keras Implementation (adapted for any input size)

```python
def build_alexnet(input_shape=(227, 227, 3), n_classes=1000):
    return models.Sequential([
        # Conv Block 1: large kernel, large stride
        layers.Conv2D(96, (11,11), strides=4, activation='relu',
                      input_shape=input_shape, padding='valid'),
        layers.MaxPooling2D((3,3), strides=2),

        # Conv Block 2: medium kernel
        layers.Conv2D(256, (5,5), activation='relu', padding='same'),
        layers.MaxPooling2D((3,3), strides=2),

        # Conv Blocks 3-5: small 3×3 kernels
        layers.Conv2D(384, (3,3), activation='relu', padding='same'),
        layers.Conv2D(384, (3,3), activation='relu', padding='same'),
        layers.Conv2D(256, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((3,3), strides=2),

        layers.Flatten(),

        # Fully connected with dropout
        layers.Dense(4096, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(4096, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(n_classes, activation='softmax'),
    ])
```

### AlexNet's 5 Key Innovations

#### Innovation 1: ReLU Activation
**Previous:** sigmoid or tanh — both saturate for large inputs (gradients → 0)
**AlexNet:** ReLU(x) = max(0, x) — does not saturate for positive values; gradient is always 1 for positive activations

**Why this matters:** A 5-layer network with tanh suffers vanishing gradients — lower layers receive almost zero gradient and barely learn. With ReLU, gradients flow directly through positive activations. The paper showed AlexNet trained 6× faster with ReLU than with tanh on CIFAR-10.

#### Innovation 2: Dropout (Regularization)
**Previous:** L2 regularization; weight decay. No explicit stochastic technique.
**AlexNet:** After FC6 and FC7, randomly zero out 50% of neuron outputs during training.

**Why this works:** Forces the network to learn redundant representations — no single neuron can memorize one pattern because it might be dropped. Acts as training an ensemble of 2^N different networks simultaneously. At inference, all neurons are active but outputs are scaled by (1-dropout_rate) in older implementations (in modern Keras, scaling is handled during training).

**Without dropout:** AlexNet overfit severely. The authors describe dropout as essential — adding it reduced test error by about 2%.

#### Innovation 3: GPU Training (Two GTX 580s)
AlexNet was split across two GPUs — half the filters on each GPU, with cross-GPU communication only at certain layers. This made training the 60M-parameter network on 1.2M images feasible. Without GPUs, training would have taken weeks instead of 5-6 days.

This single engineering decision proved that deep learning was computationally feasible at scale, triggering the entire GPU-for-deep-learning industry.

#### Innovation 4: Data Augmentation
Two types:
- **Random crops:** From 256×256, randomly extract 224×224 crops. At test time, use 5 crops (corners + center) + horizontal flips = 10 augmented views, average predictions.
- **PCA colour augmentation:** Add random multiples of the principal components of the pixel colour space. This makes the model invariant to changes in illumination and colour.

This is exactly what you implemented in Lecture 6, now used at the scale of 1.2M images.

#### Innovation 5: Local Response Normalization (LRN)
After Conv1 and Conv2, AlexNet applies LRN:
```
b[x,y,i] = a[x,y,i] / ( k + α × Σ a[x,y,j]² )^β
```
Where the sum is over `n` adjacent channels j around channel i.

**Intuition:** Lateral inhibition — if one neuron fires very strongly, it suppresses neighbouring neurons. This was inspired by the brain's lateral inhibition mechanism. In practice, LRN was abandoned in later architectures (VGGNet showed it didn't help significantly), but it appears in the original AlexNet.

---

## 6. LeNet vs AlexNet — Side-by-Side Comparison

| Property | LeNet-5 (1998) | AlexNet (2012) |
|----------|---------------|----------------|
| Input size | 32×32×1 (grayscale) | 224×224×3 (RGB) |
| Depth | 5 trainable layers | 8 trainable layers |
| Activation | tanh | ReLU |
| Pooling | AvgPool | MaxPool |
| Regularization | None | Dropout(0.5) |
| Normalization | None | LRN |
| Parameters | ~60K | ~60M (1000× more) |
| Task | 10-class digits | 1000-class ImageNet |
| Training hardware | CPU | 2 × GTX 580 GPUs |
| Dataset size | 60K images | 1.2M images |
| Top-1 accuracy | ~99% (MNIST) | ~57% top-1 (ILSVRC) |
| Augmentation | None | Random crop + PCA |

**The 14-year gap:** Nothing comparable to AlexNet appeared between 1998 and 2012. The reasons: not enough data (ImageNet launched in 2010), not enough compute (GPUs became powerful enough ~2010), and insufficient understanding of how to prevent overfitting at this scale (dropout was developed 2012).

---

## 7. What is Autotune (tf.data.AUTOTUNE)?

### The problem it solves

```python
dataset.prefetch(buffer_size=2)  # hardcoded — how do you know 2 is optimal?
dataset.map(preprocess, num_parallel_calls=4)  # hardcoded — depends on your CPU
```

Different machines have different CPU core counts. Hardcoding parallelism values makes your pipeline suboptimal on most machines.

### tf.data.AUTOTUNE

```python
AUTOTUNE = tf.data.AUTOTUNE  # or tf.data.experimental.AUTOTUNE in older TF

dataset = dataset.map(preprocess_fn, num_parallel_calls=AUTOTUNE)
dataset = dataset.prefetch(AUTOTUNE)
```

TensorFlow measures the actual throughput of each pipeline stage and dynamically adjusts parallelism at runtime to maximize GPU utilization.

### How it works

A GPU training loop has two phases:
1. **GPU forward/backward pass:** GPU is busy, CPU is idle
2. **Data loading for next batch:** CPU is busy, GPU is idle

Ideally, you want these to overlap — while the GPU processes batch N, the CPU should be preparing batch N+1. `prefetch(AUTOTUNE)` keeps a buffer of pre-loaded batches. `map(..., AUTOTUNE)` distributes preprocessing across all available CPU cores.

### The pattern every pipeline should use

```python
train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
    .shuffle(buffer_size=1000)
    .batch(32)
    .map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)
    .prefetch(tf.data.AUTOTUNE)
)
```

This ensures your GPU never starves — there's always a batch ready.

**Analogy:** A restaurant kitchen. Without AUTOTUNE: the chef waits for ingredients to arrive before cooking. With AUTOTUNE: the prep station is always 2 dishes ahead, so the chef never stops cooking.

---

## 8. Connection to the Self-Driving Car Pipeline

Both LeNet and AlexNet map directly onto your pipeline:

```
LeNet role in self-driving:
  - Lightweight traffic sign digit reader (speed limit "60" → parse the digit)
  - License plate number recognition
  - Real-time classification on embedded hardware (32×32 input, 60K params = fast)

AlexNet role in self-driving:
  - The first real backbone for complex scene understanding
  - The FC layers can be replaced with GAP for a fully convolutional backbone
  - AlexNet pre-trained on ImageNet already knows: cars, pedestrians, traffic lights,
    road signs — exactly the objects your pipeline needs to detect

Architecture progression you'll build:
  Lecture 7:  backbone_lenet.py (tiny, fast, for simple classification)
  Lecture 7:  backbone_alexnet.py (larger, for 4-class driving scene)
  Lecture 8:  BatchNorm + Dropout → better backbone_v1
  Lectures 13-15: VGGNet, ResNet → backbone_v2 (best)
  Lecture 16: Transfer Learning from ImageNet → backbone_v3 (production-ready)
```

The journey from LeNet (60K params, 1998) to your final backbone_v3 (pretrained ResNet, 25M params, 2026) is the entire history of deep learning compressed into your assignments.
