# Lecture 1: Introduction to Computer Vision & Visual Cortex
### Assignments

> Gate rule: all 4 assignments submitted before Lecture 2 opens.
> Every assignment must produce measurable output — a number, a plot, or a saved file.
> Work in `lectures/lecture_01/build/`

---

## Assignment 1 — Reproduce (Core Concept from Scratch)

**Topic:** Images as NumPy arrays — pixel-level understanding
**Prior lectures used:** None (this is Lecture 1)
**Deliverable:** `build/assignment_01.py`

**Task:**
Without using any high-level image processing functions, explore an image purely through NumPy operations.

1. Load any image using `cv2.imread()`
2. Print: shape, dtype, total number of pixels, total number of values stored
3. Access and print the pixel value at 5 different (row, col) positions of your choice
4. Compute and print for the full image:
   - Overall min pixel value
   - Overall max pixel value
   - Overall mean pixel value (as float)
   - Overall standard deviation
5. Compute the same 4 statistics (min, max, mean, std) separately for each of the 3 channels (B, G, R in OpenCV order)
6. Answer in a comment: Which channel has the highest mean? What does that tell you about the dominant colour in your image?

**Required output (printed to console):**
```
Shape: (H, W, 3)
Dtype: uint8
Total pixels: N
Total values stored: N

Full image stats:
  min=X  max=X  mean=X.XX  std=X.XX

Per-channel stats:
  B: min=X  max=X  mean=X.XX  std=X.XX
  G: min=X  max=X  mean=X.XX  std=X.XX
  R: min=X  max=X  mean=X.XX  std=X.XX
```

---

## Assignment 2 — Modify & Experiment

**Topic:** Pixel value distributions and colour channel behaviour
**Prior lectures used:** Assignment 1 (builds directly on it)
**Deliverable:** `build/assignment_02.py`

**Task:**
Experiment with how pixel values change across colour modes, and understand what histograms reveal about an image.

1. Load the same image in both BGR colour mode and grayscale mode
2. Plot a pixel intensity histogram for:
   - The grayscale image (single histogram)
   - Each of the 3 BGR channels as separate overlapping histograms on one plot
   - Use matplotlib, 256 bins, range [0, 255]
3. Create and save two modified versions of the original image:
   - A **darkened** version: multiply all pixel values by 0.4 (remember to clip to [0, 255] and convert back to uint8)
   - A **brightened** version: multiply all pixel values by 1.6 (same clipping rule)
4. Plot the histograms of the original, darkened, and brightened images side by side
5. Answer in a comment block at the end:
   - What shifts in the histogram when you darken vs brighten?
   - Why must you clip values at 255 instead of letting them overflow?
   - What would happen if you used uint8 arithmetic directly (no float conversion)?

**Required output:**
- 2 saved plot images in `outputs/`
- Console print: the mean pixel value of original, darkened, and brightened versions

---

## Assignment 3 — Pipeline Integration

**Topic:** Start building `modules/data_loader.py`
**Prior lectures used:** Assignments 1 & 2
**Deliverable:** `modules/data_loader.py` (create/edit this file)

**Task:**
Write the skeleton of the first real module in the self-driving car pipeline. This module will be imported by every future module.

Implement these 4 functions:

```python
def load_image(path: str) -> np.ndarray:
    """
    Load image from path. Returns BGR uint8 array.
    Raises FileNotFoundError if path does not exist.
    Prints shape and dtype on load.
    """

def to_rgb(image: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to RGB. Returns RGB uint8 array.
    """

def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to grayscale. Returns 2D uint8 array.
    """

def normalize(image: np.ndarray) -> np.ndarray:
    """
    Normalize pixel values to [0.0, 1.0].
    Returns float32 array of same spatial shape.
    """

def get_stats(image: np.ndarray) -> dict:
    """
    Compute per-channel stats for a BGR or grayscale image.
    Returns dict: {channel_name: {min, max, mean, std}}
    """
```

Test all 5 functions on at least 3 different images and print their stats.

**Required output:**
```
Loaded: image1.jpg | Shape: (H, W, 3) | Dtype: uint8
Stats for image1.jpg:
  B: min=X max=X mean=X.XX std=X.XX
  G: min=X max=X mean=X.XX std=X.XX
  R: min=X max=X mean=X.XX std=X.XX
... (repeat for 3 images)
```

---

## Assignment 4 — Research & Reflection

**Topic:** The Hubel & Wiesel experiment and its connection to CNNs
**Prior lectures used:** None (conceptual)
**Deliverable:** `build/assignment_04.py` (write your answer as a multi-line string / comment)

**Task:**
This is a written assignment inside a Python file. No code to run — but it must be complete and specific.

Answer the following 3 questions in your own words (not copied from anywhere). Minimum 3 sentences each:

1. **The Experiment:** What did Hubel and Wiesel physically do in their experiment, and what were the two types of cells they discovered? What is the difference between a simple cell and a complex cell?

2. **The Connection:** How does the simple cell → complex cell hierarchy directly explain why CNNs use small local convolutional filters followed by pooling layers? Map each biological concept to a specific CNN component.

3. **The Why:** Why does spatial invariance (the ability to recognise a pattern regardless of exact position) matter for a self-driving car? Give one concrete example from the driving domain where a model without spatial invariance would fail.

**Format:**
```python
Q1 = """
Your answer here...
"""

Q2 = """
Your answer here...
"""

Q3 = """
Your answer here...
"""
```
