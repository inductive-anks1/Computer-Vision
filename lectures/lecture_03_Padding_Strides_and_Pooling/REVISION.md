# Pre-Lecture 3 Revision — Consolidating Lectures 1 and 2
### Complete before starting Lecture 3 assignments

---

## Quick Recall (10 min)
*Answer from memory — no notes. Write answers before checking.*

1. What is the output size when applying a 5×5 kernel to a 100×100 image with no padding and stride=1? Now with stride=2?
2. The Sobel vertical kernel has values `[[-1,0,1],[-2,0,2],[-1,0,1]]`. Why does the centre row get weight 2 instead of 1?
3. After calling `convolve2d` with a Sobel kernel, the output contains values like −1020 and +1020. Why can't you directly cast this to `uint8`? What must you do first?

---

## Connection Exercise (20 min)

**Linking Lectures 1 + 2 → Lecture 3:**

In Lecture 1, you learned that V1 simple cells detect oriented edges at specific retinal positions. In Lecture 2, you learned that the Sobel kernel detects oriented edges via convolution. In Lecture 3, you will learn about pooling, which introduces spatial invariance — the ability to detect a feature regardless of its exact position.

Answer this in writing (3–5 sentences):

*"A simple cell in V1 fires only when an oriented edge lands at exactly the right spot on the retina. But you can still recognise a cat whether it's on the left or right side of an image. Something in the visual system must be aggregating the simple cell responses over a neighbourhood — discarding exact position information and preserving only 'was this feature here somewhere?' Think about: what operation could bridge from position-sensitive simple cells to position-insensitive recognition? How would you implement this in a program using only NumPy?"*

---

## Code Check (30 min)

This verifies that your Lecture 2 work still runs correctly before you extend it in Lecture 3.

```python
# Run this — if it works cleanly, you are ready for Lecture 3 assignments
import sys
sys.path.insert(0, 'path/to/Vision-Domain')  # adjust path

import numpy as np
import cv2
from modules.data_loader import load_image, to_grayscale, normalize
from modules.feature_extractor import apply_kernel, detect_edges_sobel, extract_features

# Load any image
img = load_image('data/raw/your_image.jpg')
gray = to_grayscale(img)    # should return float32 2D array

# Test the kernel you built in Assignment 2
sobel_v = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
edge_map = apply_kernel(gray, sobel_v)

# Test the full edge detector from Assignment 3
edges_sobel = detect_edges_sobel(img)   # should return uint8, shape (H-2, W-2)
edges_canny = extract_features(img, method='canny')

# Verify outputs
assert gray.dtype == np.float32,        f"to_grayscale should return float32"
assert len(gray.shape) == 2,            f"to_grayscale should return 2D array"
assert edge_map.dtype == np.float32,    f"apply_kernel should return float32"
assert edges_sobel.dtype == np.uint8,   f"detect_edges_sobel should return uint8"

# Check that edges are being detected (non-trivial output)
assert edges_sobel.max() > 50,          f"Sobel edge map looks empty — check your gradient magnitude"
assert edges_canny.max() > 0,           f"Canny output looks empty — check low/high thresholds"

print("All checks passed. Lecture 2 pipeline is intact.")
print(f"Grayscale shape: {gray.shape}, dtype: {gray.dtype}")
print(f"Sobel edges — shape: {edges_sobel.shape}, max: {edges_sobel.max()}")

# Compute the metric from Lecture 2 Assignment 3
above_threshold = (edges_sobel > 128).sum() / edges_sobel.size * 100
print(f"% pixels above threshold 128: {above_threshold:.2f}%")
```

If any assertion fails, fix `feature_extractor.py` before proceeding. Lecture 3 assignments extend this module directly.
