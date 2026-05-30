# Lecture 4: Convolution on RGB Images, Multi-Kernel CNNs & Parameter Counting
### Assignments

> Gate rule: all assignments submitted before Lecture 5 opens.
> Every assignment must produce a measurable numeric output.
> Work in `lectures/lecture_04/build/`
> All assignments oriented toward the self-driving car perception pipeline.

---

## Assignment 1 — Reproduce (RGB Convolution from Scratch)

**Topic:** Multi-channel convolution on a driving scene image — manual implementation
**Prior lectures used:** Lecture 2 (convolve2d), Lecture 3 (padding/stride), Lecture 1 (BGR loading, float32)
**Deliverable:** `build/assignment_01.py`

**Part A — RGB convolution from scratch:**
```python
def convolve_rgb(image: np.ndarray,
                 kernel: np.ndarray,
                 padding: int = 0,
                 stride: int = 1) -> np.ndarray:
    """
    3D convolution: RGB image × 3D kernel → one 2D feature map.

    Args:
        image:   (H, W, C) float32 — RGB image
        kernel:  (k, k, C) float32 — kernel with same channel depth as image
        padding: zero-padding on each side
        stride:  step size

    Returns:
        float32 array shape (out_h, out_w) — single feature map
    """
```
The operation: for each (i,j) position, extract the (k×k×C) patch and compute
`np.sum(patch * kernel)` — element-wise multiply across ALL channels, then sum everything.

Verify: apply the same kernel via `cv2.filter2D` on each channel separately (then sum) and compare.
**Required metric:** Max absolute difference between your implementation and the channel-by-channel cv2 approach (should be < 1e-3).

**Part B — Multiple kernels → multiple feature maps:**
```python
def convolve_rgb_multi(image: np.ndarray,
                       kernels: list,
                       padding: int = 0,
                       stride: int = 1) -> np.ndarray:
    """
    Apply N different 3D kernels to the same RGB image.
    kernels: list of N arrays each shape (k, k, C)
    Returns: (out_h, out_w, N) — N stacked feature maps
    """
```
Apply 4 handcrafted RGB kernels to a road scene image:
- Kernel 1: detects red channel edges (for brake lights and traffic lights)
- Kernel 2: detects green channel edges (for traffic lights and vegetation boundaries)
- Kernel 3: detects luminance edges (sum of channels, like grayscale Sobel)
- Kernel 4: responds to white/bright regions (lane markings)

Design each kernel as a `(3, 3, 3)` array — use your understanding of the RGB channels to set the values.
**Required metric:** For each of the 4 feature maps, print: min, max, mean, std. Comment which kernel produced the highest response on your road scene image and why.

---

## Assignment 2 — Modify & Experiment (Parameter Counting & Architecture Design)

**Topic:** Parameter auditing + designing a compact CNN for a road-scene classification task
**Prior lectures used:** Lecture 3 (output size formula), this lecture's NOTES_MASTER Section 5
**Deliverable:** `build/assignment_02.py`

**Part A — Build and count parameters from scratch (no Keras):**
```python
def count_conv_params(kernel_size: int,
                      in_channels: int,
                      num_filters: int) -> dict:
    """
    Returns dict with:
    - weights_per_filter: k*k*in_channels
    - bias_per_filter: 1
    - total_per_filter: weights + bias
    - total_layer: total_per_filter * num_filters
    """
```

Run this for the exact architecture from the class notebook (Keras model) and verify every number matches `model.summary()`.

**Part B — Design two CNN architectures for road object classification:**

Design Architecture A (compact — for embedded systems in a car):
- Input: 64×64×3 road scene patch
- Max 3 conv layers
- Total parameter budget: under 50,000

Design Architecture B (accurate — for server-side processing):
- Input: 224×224×3 road scene
- Up to 5 conv layers
- No hard parameter limit, but justify every layer

For each architecture:
1. Build it in Keras with `model.summary()`
2. Manually calculate the expected parameter count for each layer using your `count_conv_params` function
3. Verify the manual count matches Keras

**Required metric:** Print a comparison table:
```
Layer         | Kernel  | C_in | N_filters | Manual count | Keras count | Match?
```

**Part C — Written analysis:**
- How does doubling the number of filters in Layer 1 affect the parameter count in Layer 2? (Hint: C_in of Layer 2 changes)
- For the compact architecture: which layer contributes the most parameters? What does this suggest about where to cut if you need to reduce the model further?
- A self-driving car must run inference at 30 fps (33ms per frame). Fewer parameters generally means faster inference. But what is the downside of reducing parameters too aggressively for road scene classification?

---

## Assignment 3 — Pipeline Integration

**Topic:** Upgrade `modules/feature_extractor.py` to handle RGB input with multi-channel kernels
**Prior lectures used:** Lecture 2 (feature_extractor.py base), Lecture 3 (padded conv, max pool), Lecture 1 (data_loader.py)
**Deliverable:** Updated `modules/feature_extractor.py`

Add these functions to your existing `feature_extractor.py`:

```python
def convolve_rgb(image: np.ndarray,
                 kernel: np.ndarray,
                 padding: int = 0,
                 stride: int = 1) -> np.ndarray:
    """
    Multi-channel 2D convolution.
    image: (H, W, C) float32
    kernel: (k, k, C) float32
    Returns: (out_h, out_w) float32 — single feature map
    """

def extract_rgb_features(image: np.ndarray,
                         kernels: list) -> np.ndarray:
    """
    Apply N 3D kernels to an RGB image.
    image: (H, W, 3) BGR uint8 — converts to float32 internally
    kernels: list of N (k, k, 3) float32 arrays
    Returns: (out_h, out_w, N) float32 — N feature maps stacked
    """

def detect_red_regions(image: np.ndarray) -> np.ndarray:
    """
    Detect regions with high red channel relative to green and blue.
    Designed to highlight brake lights and red traffic lights in driving scenes.
    Apply a kernel that amplifies R and suppresses G, B:
        kernel[:, :, 2] = Sobel_V  (R channel — amplify)
        kernel[:, :, 1] = -Sobel_V/2  (G channel — suppress)
        kernel[:, :, 0] = -Sobel_V/2  (B channel — suppress)
    Return normalised uint8 feature map.
    """

def extract_driving_features(image: np.ndarray) -> dict:
    """
    Main entry point for driving scene feature extraction.
    Applies 3 colour-sensitive kernels:
        'red_edges':   responds to red-channel transitions (brake lights, stop signs)
        'luminance':   responds to brightness edges (all colours equally)
        'white_regions': responds to bright white areas (lane markings)
    Returns dict {'red_edges': ..., 'luminance': ..., 'white_regions': ...}
    Each value is a normalised uint8 feature map.
    """
```

**Test on 3 images from `data/raw/`** (or synthetic driving scenes if no real images):
For each image, run `extract_driving_features()` and for each of the 3 output maps print:
- Feature map shape
- % of pixels above threshold 128 (= strongly activated)
- Which image had the highest red_edges response? (Which image likely had a brake light or stop sign?)

**Required metric:** For each of the 3 images × 3 feature maps: print the % pixels above threshold 128.

---

## Assignment 4 — Research & Design (CNN Explainer + Keras Architecture)

**Topic:** Use CNN Explainer to understand what the network learns, then build a 3-layer Keras CNN for a driving classification task
**Prior lectures used:** Lectures 1–4, this lecture's Section 8 (CNN Explainer)
**Deliverable:** `build/assignment_04.py`

**Part A — CNN Explainer investigation (written, in comment block):**
1. Open [poloclub.github.io/cnn-explainer](https://poloclub.github.io/cnn-explainer) in a browser
2. Upload or use a provided image that has a clear road scene or bright-coloured object
3. Answer the following in the comment block at the bottom of the file:
   - What do the first-layer kernels look like? Describe 3 of them. Do any resemble the Sobel or Laplacian kernels you built in Lecture 2?
   - In the 2nd or 3rd layer, do the feature maps become more abstract and harder to interpret visually? What does this tell you about how deep representations differ from shallow ones?
   - Which class probability is highest for your image? Does the flattened feature vector seem to encode the right information for this prediction?

**Part B — Build a 3-layer Keras CNN for driving scene classification:**
```python
import tensorflow as tf
from tensorflow.keras import layers, models

def build_driving_cnn(input_shape=(64, 64, 3), num_classes=4):
    """
    Build a 3-conv-layer CNN for classifying road scene patches.
    Classes: 0=clear_road, 1=pedestrian, 2=vehicle, 3=traffic_sign

    Architecture requirements:
    - Layer 1: 16 filters, 3x3, same padding, ReLU — learns low-level colour edges
    - MaxPool 2x2
    - Layer 2: 32 filters, 3x3, same padding, ReLU — learns shapes from colour features
    - MaxPool 2x2
    - Layer 3: 64 filters, 3x3, same padding, ReLU — learns object-level patterns
    - Global Average Pooling (not Flatten) — produces compact feature vector
    - Dense(num_classes, activation='softmax')
    """
```

Print `model.summary()`. Then answer:
- What is the shape of the feature vector produced by GAP?
- How many parameters does this model have total?
- Compare: if you replaced GAP with Flatten, how many parameters would the Dense layer add?

**Required metric:**
1. Print the full model summary
2. Print a manually-computed parameter count table (one row per conv layer)
3. Print: "GAP output size: X. Flatten output size: Y. Dense params with GAP: A. Dense params with Flatten: B."
