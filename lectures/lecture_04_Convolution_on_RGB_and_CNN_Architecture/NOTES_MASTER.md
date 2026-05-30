# Lecture 4: Convolution on RGB Images, Multi-Kernel CNNs & Parameter Counting
### Master Notes

---

## 1. From Grayscale to RGB — The Image Becomes a Cuboid

**Recall Lecture 1:** A grayscale image is a 2D array — shape `(H, W)`. Each entry is one number: the intensity of one pixel (0–255). You can picture it as a flat grid.

An RGB image is fundamentally different in shape. It is a **3D tensor** — shape `(H, W, 3)`. Each pixel is now three numbers stacked behind it: one for Red, one for Green, one for Blue. Visually: not a flat grid but a **cuboid** (or rectangular prism) with three layers of depth.

```
Grayscale: (H, W)       RGB: (H, W, 3) — three stacked grids
                        ┌────────────────┐
  ┌────────────┐        │  R channel     │  ← grid of Red values
  │  pixel     │  →     │  G channel     │  ← grid of Green values
  │  value     │        │  B channel     │  ← grid of Blue values
  └────────────┘        └────────────────┘
```

In NumPy terms:
```python
gray_pixel   = image[10, 20]           # one number
rgb_pixel    = image[10, 20, :]        # [R_value, G_value, B_value]
r_channel    = image[:, :, 0]          # full Red channel (H×W array)
```

**The tensor vocabulary:**
- 1D tensor = vector: `[0, 10, 20]`
- 2D tensor = matrix (grayscale image): `[[...], [...], ...]`
- 3D tensor = cuboid (RGB image): `[[[R,G,B], [R,G,B], ...], ...]`

NumPy handles all of these natively. This is why the word "tensor" in deep learning just means "multi-dimensional array."

---

## 2. What Does a Convolution Kernel Look Like for an RGB Image?

**The problem with the Lecture 2 kernel:** The Sobel kernel was 2D: `(3, 3)`. If you try to slide a 2D kernel over a 3D image, the dimensions don't match. A 3D input needs a 3D kernel.

**The key insight:** For a 3D input of shape `(H, W, C_in)`, each kernel must be `(k, k, C_in)` — the kernel's depth must match the input's depth.

For an RGB image (`C_in = 3`) with a 3×3 kernel:
```
Input patch at position (i,j): shape (3, 3, 3)  — 27 numbers
Kernel:                          shape (3, 3, 3)  — 27 numbers
Operation:                       element-wise multiply all 27 pairs → sum all 27 products → ONE scalar
```

**The flashlight analogy extended:** In Lecture 2, the flashlight was a flat 2D patch. Now the flashlight is a cube — it illuminates a 3D block of the image (3×3 wide, 3 channels deep). The kernel values determine how to weight each of the 27 numbers in that cube to produce one output.

```python
# The core computation for one position (i, j):
patch = image[i:i+3, j:j+3, :]   # shape (3, 3, 3)
output[i, j] = np.sum(patch * kernel)  # element-wise multiply, sum ALL 27 values
```

**Result:** One kernel applied to an RGB image produces ONE 2D feature map — shape `(H', W', 1)`. The three channels are collapsed into one number per position through the dot product.

---

## 3. Multiple Kernels → Multiple Output Channels

One kernel detects one kind of feature. To build a rich representation, you use **N kernels simultaneously**. Each kernel independently slides over the same input and produces its own 2D feature map.

```
Input: (H, W, 3)
       ├── Kernel 1 → Feature map 1: (H', W')
       ├── Kernel 2 → Feature map 2: (H', W')
       ├── Kernel 3 → Feature map 3: (H', W')
       │   ...
       └── Kernel N → Feature map N: (H', W')

Stack all N feature maps → Output: (H', W', N)
```

This is why in Keras: `Conv2D(filters=N, kernel_size=(3,3))` — the first argument is N, the number of kernels. The output depth equals the number of kernels.

**What does each kernel learn?**
- Kernel 1 might learn to detect vertical color edges
- Kernel 2 might detect horizontal transitions
- Kernel 3 might respond to red regions (brake lights!)
- Kernel 4 might detect diagonal edges
- ...

The network learns these through backpropagation — you don't specify what each kernel should do. In Lecture 2, you hand-designed the Sobel kernel. In a CNN, the kernel values are random at initialisation and gradually adjust to whatever feature best reduces the loss.

---

## 4. The Second Conv Layer: Kernels Have Depth = Previous Output Depth

This is the point that confuses most beginners. Here is the key rule:

**At each conv layer, the kernel depth = the number of output channels from the previous layer.**

If Layer 1 uses 10 kernels and produces output of shape `(H', W', 10)`, then Layer 2's kernels must each be `(k, k, 10)` — not `(k, k, 3)` anymore.

```
Layer 1: RGB input (H×W×3)   + 10 kernels of (3×3×3)  → output (H'×W'×10)
Layer 2: input (H'×W'×10)    + 20 kernels of (3×3×10) → output (H''×W''×20)
Layer 3: input (H''×W''×20)  + 4  kernels of (3×3×20) → output (H'''×W'''×4)
```

Each subsequent layer combines information across all feature maps from the previous layer. By Layer 3, each kernel is looking at 20 different feature maps simultaneously and learning to combine them into a higher-level representation. This is how a CNN builds from "edges" (Layer 1) to "shapes" (Layer 2) to "objects" (Layer 3).

---

## 5. Parameter Counting — How Many Weights Does a Conv Layer Have?

This is a critical interview question and directly observable in Keras's `model.summary()`.

**One filter/kernel has:**
```
parameters = k × k × C_in + 1 (bias)
```
The `+1` is the bias term — just like the bias in MLP neurons, it shifts the output up or down.

**One Conv layer with N filters has:**
```
parameters = N × (k × k × C_in + 1)
```

**Worked examples:**

| Layer | k | C_in | N_filters | Params per filter | Total params |
|-------|---|------|-----------|------------------|-------------|
| Conv2D(16, 3×3) on RGB | 3 | 3 | 16 | 3×3×3+1 = 28 | 16×28 = **448** |
| Conv2D(32, 3×3) after 16 channels | 3 | 16 | 32 | 3×3×16+1 = 145 | 32×145 = **4,640** |
| Conv2D(64, 3×3) after 32 channels | 3 | 32 | 64 | 3×3×32+1 = 289 | 64×289 = **18,496** |

**Verify with Keras from the class notebook:**
```python
# Conv2D(16, (3,3)) on 100×100×3:
# Params = 16 × (3×3×3 + 1) = 16 × 28 = 448
# ✓ Matches model.summary() output exactly
```

**Why parameter count matters:**
- Each parameter must be stored in memory and updated during training
- More parameters → more expressive but slower to train and more prone to overfitting
- A 3×3 conv on a 224×224 image has the same parameters regardless of image size — this is parameter efficiency (only depends on kernel size and channel counts, not spatial dimensions)

---

## 6. CNN as an MLP in Disguise — Training is Identical

**The MLP you know:**
```
y = W × x + bias   →   ReLU(y)   →   next layer
```
W is a weight matrix. Training finds the values of W that minimise the loss.

**A CNN layer:**
```
y[i,j] = Σ(kernel ⊙ patch[i,j]) + bias   →   ReLU(y)   →   next layer
```
The kernel values ARE the weight matrix. Training finds the kernel values that minimise the loss.

**The analogy (from the lecture slides):**

| MLP | CNN |
|-----|-----|
| Weight matrix W | Kernel tensor K |
| W × x (dot product with all inputs) | K ⊙ patch (dot product with local patch) |
| Each neuron sees all inputs | Each neuron sees only a local patch |
| N weights per neuron | k×k×C_in weights per kernel position |
| Learn W via backprop | Learn K via backprop |
| ReLU activation | ReLU activation |
| Dropout, BatchNorm | Dropout, BatchNorm |

**Training a CNN works exactly like training an MLP:**
1. Forward pass: input → conv → ReLU → pool → ... → output prediction
2. Compute loss: compare prediction vs ground truth
3. Backward pass (backpropagation): compute gradient of loss w.r.t. every kernel value
4. Update: subtract gradient × learning rate from each kernel value
5. Repeat until convergence

**The only difference from an MLP:** instead of one giant weight matrix connecting all neurons, you have many small kernels that are shared across all spatial positions (weight sharing). This is why CNNs have far fewer parameters than MLPs for image inputs.

---

## 7. Global Average Pooling — Collapsing the Spatial Dimensions

After all conv + pool layers, you have a 3D feature volume: `(H', W', C)`. This must become a 1D vector for the classifier.

**Option A — Flatten:** Unroll the 3D tensor into a 1D vector of size `H' × W' × C`. For a 7×7×512 final feature volume: 7×7×512 = 25,088 values. Then a fully-connected layer maps this to class scores.

**Option B — Global Average Pooling (GAP):** For each of the C feature maps, compute the average over all H'×W' spatial positions → one number per channel → output is a vector of size C. For a 7×7×100 feature volume: GAP produces a vector `[a1, a2, ..., a100]` where `ai` is the average activation of the i-th feature map over the whole image.

```
feature volume (H', W', C)   ──GAP──►   [a1, a2, ..., aC]   shape: (C,)
     7×7×100                                  (100,)
```

**Why GAP is better than Flatten:**
- No parameters (flatten + FC has many parameters)
- Regularizes naturally — each ai must represent one concept cleanly
- Enables Class Activation Maps (CAMs): multiply each ai by the classifier weights → highlight the image regions that drove the classification

**The interpretation of each ai:** After many training iterations, the network learns that "if a100 is high, the image contains a red traffic light." GAP then says: "on average over the entire image, how strongly did filter 100 activate?" If a100 is large, the network found red-light-like features somewhere.

---

## 8. CNN Explainer — Seeing the Network Think

**CNN Explainer** (poloclub.github.io/cnn-explainer) is an interactive visualization built by Georgia Tech researchers. It runs a real tiny CNN (trained on ImageNet) live in your browser and lets you see:

1. **First-layer kernels**: exactly as predicted in Lecture 1 — they look like Sobel-style edge detectors, colour blobs, and oriented bars
2. **Feature maps**: what each kernel "sees" when applied to your image — click on a neuron to see which part of the input it responds to
3. **Activation maps**: how ReLU zeros out negative values
4. **Flattening → FC → Softmax**: watch the feature vector flow through to a class prediction

**Why this matters for understanding:** The first-layer kernels in a network trained on ImageNet are strikingly similar to the Sobel, Laplacian, and Gaussian kernels you implemented by hand in Lectures 2–3. This is not a coincidence — they are the optimal linear filters for detecting the low-level structure present in natural images. The network discovers this from data alone.

**How to use it for study:**
- Upload a photo of a road or car
- Look at the first-layer feature maps — which ones respond to lane lines? Which to headlights?
- Click through to the deeper layers — the feature maps become less interpretable visually but encode higher-level concepts

---

## 9. Self-Driving Car Connection — Why RGB Matters

Lecture 2 kernels worked on grayscale. But for self-driving cars, colour carries critical information that grayscale discards:

| Scene element | Colour signal | Grayscale problem |
|---------------|--------------|-------------------|
| Traffic light | Red/Green/Yellow | All lights same intensity |
| Brake lights | Red | Same intensity as many road features |
| Lane markings | White/Yellow on black | OK in grayscale but colour confirms |
| Road signs | Specific colour codes | Critical for regulatory sign classification |
| Sky/road boundary | Blue sky vs grey road | Similar intensity, distinct colour |

A CNN processing RGB simultaneously learns all of these colour-to-feature associations in its first layer kernels. By the time you reach the feature vector, it encodes "red light detected" as a combination of activations across multiple colour-sensitive filters.

The feature extractor in your self-driving pipeline (`modules/feature_extractor.py`) should now be upgraded to process RGB input using multi-channel convolution.

---

## Summary Table

| Concept | Key Point |
|---------|-----------|
| RGB image shape | `(H, W, 3)` — a 3D tensor (cuboid) |
| Kernel for RGB | Must have depth = C_in; shape `(k, k, C_in)` |
| One kernel output | One 2D feature map — shape `(H', W')` |
| N kernels output | N feature maps stacked — shape `(H', W', N)` |
| Layer 2 kernel depth | = Number of filters in Layer 1 |
| Params per filter | `k × k × C_in + 1 (bias)` |
| Total params in layer | `N_filters × (k × k × C_in + 1)` |
| CNN training | Identical to MLP: forward pass → loss → backprop → update kernel values |
| GAP | Average each feature map → one value per channel → compact feature vector |
| CNN Explainer | Interactive browser tool at poloclub.github.io/cnn-explainer |
| Colour matters | RGB carries traffic light colour, brake lights, road sign colours — grayscale loses these |
