# Lecture 3: Padding, Strides & Pooling
### Assignments

> Gate rule: all assignments submitted before Lecture 4 opens.
> Every assignment must produce a measurable numeric output.
> Work in `lectures/lecture_03/build/`

---

## Assignment 1 — Reproduce (Core Concepts from Scratch)

**Topic:** Extend your `convolve2d` from Lecture 2 to support padding and stride
**Prior lectures used:** Lecture 2 (manual convolution), Lecture 1 (image loading, float32)
**Deliverable:** `build/assignment_01.py`

**Part A — Padded convolution:**
```python
def convolve2d(image: np.ndarray,
               kernel: np.ndarray,
               padding: int = 0,
               stride: int = 1) -> np.ndarray:
    """
    Manual 2D convolution with padding and stride.
    - padding: number of zero rows/cols added on each side
    - stride: step size of kernel movement
    - output size: floor((n + 2*padding - k) / stride) + 1
    - Returns float32 array
    """
```

Verify Part A: apply 3×3 identity kernel with `padding=1, stride=1` to a grayscale image.
**Required metric:** assert `output.shape == input.shape` (same padding preserves size). Print the shape.

**Part B — Stride > 1:**
Apply the Sobel vertical kernel with `stride=1`, `stride=2`, and `stride=3` to the same image.
**Required metric:** Print the output shape for each stride value. Verify against the formula.

**Part C — Manual max pooling from scratch:**
```python
def max_pool2d(feature_map: np.ndarray,
               pool_size: int = 2,
               stride: int = 2) -> np.ndarray:
    """
    Manual 2D max pooling.
    At each (pool_size × pool_size) window, take the maximum value.
    Return float32 array.
    """
```
Apply to a 8×8 array of your choice with pool_size=2, stride=2.
**Required metric:** Print input shape, output shape, and the max value of the output.

---

## Assignment 2 — Modify & Experiment

**Topic:** Visualise how padding and stride change what a network "sees"
**Prior lectures used:** Lecture 2 (kernels, normalisation), Assignment 1 (extended convolve2d), Lecture 1 (histograms)
**Deliverable:** `build/assignment_02.py`

**Part A — Padding effect on border pixels:**
1. Take one grayscale image. Apply Sobel V with `padding=0` and with `padding=1` (same padding).
2. Plot both edge maps side by side. Zoom into the top-left 20×20 pixel region of each.
3. **Required metric:** For the top-left 10×10 region of both outputs, print the mean edge intensity. The padded version should show edge response at the border; the unpadded version will have none.

**Part B — Stride effect on spatial resolution:**
1. Apply Sobel V with `stride=1, 2, 3, 4` to the same image.
2. Plot all 4 outputs in a 1×4 grid. Add a title showing the output shape.
3. **Required metric:** Print the number of pixels in each output (height × width). Show that the reduction follows the formula.

**Part C — Max pool vs average pool comparison:**
```python
def avg_pool2d(feature_map: np.ndarray,
               pool_size: int = 2,
               stride: int = 2) -> np.ndarray:
    """Manual average pooling — same interface as max_pool2d."""
```
1. Apply a Sobel V kernel to get an edge map (float32).
2. Apply max pooling and average pooling (both 2×2, stride=2) to the same edge map.
3. Plot the edge map, max-pooled result, and avg-pooled result side by side.
4. **Required metric:** Print the std of the max-pooled output vs avg-pooled output. Explain in a comment which has higher std and why (max pooling preserves peaks; avg pooling smooths them).

**Written analysis (as comment block at end of file):**
- If you want to preserve spatial detail and just detect rough edge locations, which do you choose: max pool or avg pool? Why?
- A stride=2 convolution vs a stride=1 conv followed by 2×2 max pool — both halve the spatial size. What is the key difference in how they downsample?

---

## Assignment 3 — Pipeline Integration

**Topic:** Extend `modules/feature_extractor.py` with padding, stride, and pooling support
**Prior lectures used:** Lecture 2 (feature_extractor.py base), Lecture 1 (data_loader.py), this lecture's A1
**Deliverable:** Updated `modules/feature_extractor.py`

Add these functions to your existing `feature_extractor.py` from Lecture 2:

```python
def apply_kernel_padded(image: np.ndarray,
                        kernel: np.ndarray,
                        padding: int = 0,
                        stride: int = 1) -> np.ndarray:
    """
    Apply any kernel with configurable padding and stride.
    Uses your convolve2d from Assignment 1.
    Returns float32 (values can be negative).
    """

def max_pool(feature_map: np.ndarray,
             pool_size: int = 2,
             stride: int = 2) -> np.ndarray:
    """
    Max pool a 2D feature map. Returns float32.
    """

def extract_feature_vector(image: np.ndarray) -> np.ndarray:
    """
    Mini feature extractor pipeline:
    1. Convert to grayscale (use your perceptual formula)
    2. Apply Sobel V and Sobel H with same padding (p=1, s=1)
    3. Compute gradient magnitude
    4. Apply 2x2 max pool (stride=2) twice
    5. Flatten to 1D vector
    6. L2-normalise the vector (so it can be compared with cosine similarity)
    Return: 1D float32 array
    """
```

**Test integration:**
Load 3 images from `data/raw/` using `data_loader.load_image()`. For each image:
- Run `extract_feature_vector()`
- Print the output shape and its L2 norm (should be 1.0 after normalisation)
- Compute cosine similarity between image 1's vector and image 2's vector: `np.dot(v1, v2)`

**Required metric:** For each image pair, print the cosine similarity value. Values near 1.0 = similar images, near 0 = dissimilar. Add a comment explaining what you observe about the similarities between your images.

---

## Assignment 4 — Research & Design

**Topic:** Receptive field analysis — how deep is deep enough?
**Prior lectures used:** Lecture 2 (convolution), Lecture 3 A1 (padded convolution), NOTES_MASTER Section 6
**Deliverable:** `build/assignment_04.py`

**Part A — Compute receptive field programmatically:**
```python
def compute_receptive_field(layers: list[dict]) -> list[int]:
    """
    Given a list of layer configs:
    [{'type': 'conv', 'kernel': 3, 'stride': 1, 'padding': 0},
     {'type': 'pool', 'kernel': 2, 'stride': 2},
     ...]
    Return the effective receptive field size after each layer.

    Formula (cumulative):
    rf_after_layer_n = rf_after_layer_(n-1) + (kernel - 1) * product_of_all_prior_strides
    """
```

**Part B — Run 4 architecture configurations and measure receptive fields:**
```python
architectures = {
    "Shallow_3x3": [
        {'type': 'conv', 'kernel': 3, 'stride': 1, 'padding': 1},
        {'type': 'conv', 'kernel': 3, 'stride': 1, 'padding': 1},
        {'type': 'pool', 'kernel': 2, 'stride': 2},
    ],
    "Deep_3x3": [
        {'type': 'conv', 'kernel': 3, 'stride': 1, 'padding': 1},
        {'type': 'conv', 'kernel': 3, 'stride': 1, 'padding': 1},
        {'type': 'conv', 'kernel': 3, 'stride': 1, 'padding': 1},
        {'type': 'pool', 'kernel': 2, 'stride': 2},
        {'type': 'conv', 'kernel': 3, 'stride': 1, 'padding': 1},
        {'type': 'conv', 'kernel': 3, 'stride': 1, 'padding': 1},
        {'type': 'pool', 'kernel': 2, 'stride': 2},
    ],
    "With_Stride2": [
        {'type': 'conv', 'kernel': 3, 'stride': 2, 'padding': 1},
        {'type': 'conv', 'kernel': 3, 'stride': 1, 'padding': 1},
        {'type': 'conv', 'kernel': 3, 'stride': 2, 'padding': 1},
    ],
    "Large_Kernel": [
        {'type': 'conv', 'kernel': 7, 'stride': 1, 'padding': 3},
        {'type': 'conv', 'kernel': 5, 'stride': 1, 'padding': 2},
        {'type': 'pool', 'kernel': 2, 'stride': 2},
    ],
}
```
For each architecture: print the receptive field after each layer as a table.
**Required metric:** A table: `architecture | final receptive field size`.

**Part C — Written analysis (as comment block):**
- Which architecture reaches the largest receptive field with the fewest parameters? Why?
- Two 3×3 conv layers have the same receptive field as one 5×5 layer — but how many parameters does each require? (Assume C input and C output channels.)
- In a self-driving car, the object you care most about (a pedestrian stepping off the curb) might be 30×30 pixels in a 640×480 frame. How many 3×3 conv layers (with pooling) do you need before the receptive field is large enough to capture the whole pedestrian?
