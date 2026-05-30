# Lecture 2: Image Formats, Convolution & Edge Detection
### Assignments

> Gate rule: all assignments submitted before Lecture 3 opens.
> Every assignment must produce a measurable numeric output.
> Work in `lectures/lecture_02/build/`
> Note: `Task_Week_1.ipynb` is the class task — these assignments go deeper.

---

## Assignment 1 — Reproduce (Core Concepts from Scratch)

**Topic:** Manual convolution + grayscale conversion without any library shortcuts
**Prior lectures used:** Lecture 1 (images as arrays, pixel values, float conversion)
**Deliverable:** `build/assignment_01.py`

This directly extends the class task (Task_Week_1.ipynb Q1 and Q2). Now go further:

**Part A — Grayscale from scratch:**
```python
def rgb_to_gray(image: np.ndarray) -> np.ndarray:
    # Use formula: gray = 0.299*R + 0.587*G + 0.114*B
    # Input: BGR uint8 array (OpenCV format)
    # Output: 2D float32 array, values 0.0–255.0
    # DO NOT use cv2.cvtColor or any library grayscale function
```
Verify: compute the absolute difference between your output and `cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)`.
**Required metric:** Max absolute difference between your output and OpenCV's output (should be < 2.0 due to rounding)

**Part B — Manual convolution from scratch:**
```python
def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    # Pure NumPy — no cv2.filter2D, no scipy
    # Handle arbitrary kernel sizes (3x3, 5x5, 7x7)
    # Output size: (rows - k + 1) x (cols - k + 1)
    # Return float32 array (values can be negative)
```
Verify: compute the absolute difference between your output and `cv2.filter2D`.
**Required metric:** Max absolute difference vs `cv2.filter2D` (should be < 1e-3)

**Part C — Apply and visualise:**
Apply your `convolve2d` with the Sobel vertical kernel to a grayscale image.
Normalise the output to [0, 255] using min-max scaling. Display original and edge map side by side.
**Required metric:** Print the min and max values before and after normalisation.

---

## Assignment 2 — Modify & Experiment

**Topic:** Kernel zoo — systematic exploration of how kernel values change the output
**Prior lectures used:** Lecture 1 (histograms, pixel distributions), Assignment 1 (convolve2d)
**Deliverable:** `build/assignment_02.py`

This directly extends Task_Week_1.ipynb Q3 and Q5 — but now with analysis, not just application.

Apply ALL 8 kernels from the class task to the same grayscale image. For each kernel:
1. Compute the output using your `convolve2d` from Assignment 1
2. Normalise to [0, 255]
3. Plot the original and all 8 outputs in a 3×3 grid (one title per subplot naming the kernel)
4. For each kernel output, compute and print: min, max, mean, std of output values

The 8 kernels:
```python
kernels = {
    "Identity":      [[0,0,0],[0,1,0],[0,0,0]],
    "Laplacian":     [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]],
    "Sobel_V":       [[-1,0,1],[-2,0,2],[-1,0,1]],
    "Sobel_H":       [[-1,-2,-1],[0,0,0],[1,2,1]],
    "Sharpen":       [[0,-1,0],[-1,5,-1],[0,-1,0]],
    "Laplacian2":    [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]],
    "Emboss":        [[-2,-1,0],[-1,1,1],[0,1,2]],
    "Box_Blur":      [[1/9]*3,[1/9]*3,[1/9]*3],
}
```

**Written analysis (as comment block at end of file):**
- Which kernel produced the highest std in the output? What does high std tell you?
- Why does the identity kernel produce output with mean ≈ mean of input?
- The Laplacian and its "duplicate" should produce similar outputs — do they? Why?
- What is the difference in visual output between Sobel_V and Sobel_H on a photo with strong horizontal vs vertical structure?

**Required metric:** A printed table: `kernel_name | min | max | mean | std` for all 8 kernels.

---

## Assignment 3 — Pipeline Integration

**Topic:** Build `modules/feature_extractor.py`
**Prior lectures used:** Lecture 1 (`data_loader.py`), Assignment 1 (`convolve2d`)
**Deliverable:** `modules/feature_extractor.py`

This is the first addition to the pipeline after `data_loader.py`. Implement these functions:

```python
def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale using the perceptual formula. Returns float32."""

def apply_kernel(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply any kernel to a grayscale image. Returns float32 (may be negative)."""

def detect_edges_sobel(image: np.ndarray) -> np.ndarray:
    """
    Apply Sobel vertical and horizontal kernels.
    Return gradient MAGNITUDE: sqrt(Gx^2 + Gy^2)
    Normalise result to [0, 255] uint8.
    """

def detect_edges_canny(image: np.ndarray,
                       low_thresh: int = 50,
                       high_thresh: int = 150) -> np.ndarray:
    """Apply OpenCV Canny edge detector. Returns binary edge map."""

def extract_features(image: np.ndarray, method: str = 'sobel') -> np.ndarray:
    """
    Main entry point. Takes BGR image, returns edge map.
    method: 'sobel' | 'canny'
    """
```

Test by loading 3 images from `data/raw/` using `data_loader.load_image()` (Lecture 1 module),
running `extract_features()` on each, and saving the edge maps to `outputs/`.

**Required metric:** For each image, print: method used, output shape, mean edge intensity, % of pixels above threshold 128.

---

## Assignment 4 — Research & Design

**Topic:** Gaussian blur — derive and implement
**Prior lectures used:** Assignments 1–3
**Deliverable:** `build/assignment_04.py`

This extends Task_Week_1.ipynb Q4 (Gaussian blur). Go deeper:

**Part A — Understand the Gaussian kernel:**
A 2D Gaussian kernel with standard deviation `sigma` is:
```
G(x, y) = (1 / (2πσ²)) × exp(-(x² + y²) / (2σ²))
```
Implement `gaussian_kernel(size, sigma)` that:
1. Creates a `size×size` Gaussian kernel from scratch using the formula above
2. Normalises so all values sum to 1.0 (required for proper blur — otherwise image gets brighter/darker)
3. Returns float32 array

**Part B — Apply and compare:**
- Generate Gaussian kernels for `sigma = 0.5, 1.0, 2.0, 3.0` (all with size=7)
- Apply each to the same image using your `convolve2d`
- Also compare against `cv2.GaussianBlur(image, (7,7), sigma)` for each sigma
- Plot all 4 blur levels + original in a row
- Print max absolute difference vs OpenCV version for each sigma

**Part C — Why Gaussian beats Box Blur:**
Load the same image. Apply box blur (all 1/9) and Gaussian blur (sigma=1.5) both with kernel size 7.
Zoom into a region with a sharp edge. Which one preserves the sharpness better while still smoothing noise?
Print the std of pixel values in a 50×50 smooth region for both methods — lower std = better noise removal.

**Required metric:** Max absolute error vs OpenCV's Gaussian for each sigma value.
