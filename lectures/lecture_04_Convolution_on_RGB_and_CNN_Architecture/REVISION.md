# Pre-Lecture 4 Revision — Consolidating Lectures 1 to 3
### Complete before starting Lecture 4 assignments

---

## Quick Recall (10 min)
*Answer from memory — no notes. Write answers before checking.*

1. A 100×100 grayscale image is processed by a conv layer with `padding=1, stride=2, kernel=3×3`. What is the output shape?
2. What is max pooling doing biologically? Name the specific cell type from Hubel & Wiesel's experiment that it models.
3. You have a feature map of shape `(7, 7, 64)`. You apply Global Average Pooling. What is the output shape, and what does each element of the output represent?

---

## Connection Exercise (20 min)

**Linking Lectures 1 + 2 + 3 → Lecture 4:**

In Lecture 1, you learned that V1 neurons detect oriented edges at specific positions and colours. In Lecture 2, you built Sobel kernels that detect edges in grayscale. In Lecture 3, you learned that max pooling gives spatial invariance. In Lecture 4, you will see that RGB convolution does all of this simultaneously across colour channels.

Answer this in writing (3–5 sentences):

*"In a real dashcam image, there are red brake lights, white lane markings, and grey asphalt. If you convert the image to grayscale first and then apply Sobel, which of these features might get confused with each other? Now imagine a 3×3×3 kernel where the R-channel slice looks like a Sobel and the G and B slices are all zeros — what feature would this kernel detect? How does this connect the colour perception from Lecture 1 (wavelength-sensitive cones) to the convolution operation from Lecture 2?"*

---

## Code Check (30 min)

This verifies that your Lectures 1–3 pipeline is intact before you extend it to handle RGB input.

```python
import sys
sys.path.insert(0, 'path/to/Vision-Domain')

import numpy as np
import cv2
from modules.data_loader import load_image
from modules.feature_extractor import (
    apply_kernel,
    apply_kernel_padded,
    detect_edges_sobel,
    max_pool,
    extract_feature_vector,
)

# Load any image
img = load_image('data/raw/your_image.jpg')   # (H, W, 3) BGR uint8

# --- Check Lecture 2 functions ---
sobel_v = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
import cv2
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
edge = apply_kernel(gray, sobel_v)
assert edge.dtype == np.float32, "apply_kernel should return float32"

# --- Check Lecture 3 functions ---
edge_padded = apply_kernel_padded(gray, sobel_v, padding=1, stride=1)
assert edge_padded.shape == gray.shape, "same padding should preserve shape"

pooled = max_pool(edge_padded, pool_size=2, stride=2)
expected_h = (gray.shape[0] - 2) // 2 + 1
assert pooled.shape[0] == expected_h, f"max_pool shape wrong: {pooled.shape}"

vec = extract_feature_vector(img)
assert vec is not None, "extract_feature_vector returned None"
assert abs(np.linalg.norm(vec) - 1.0) < 1e-5, f"feature vector should be L2-normalised, got norm={np.linalg.norm(vec):.4f}"

# --- Print the metrics ---
edges_sobel = detect_edges_sobel(img)
above_128 = (edges_sobel > 128).mean() * 100
print("All Lecture 1-3 checks passed.")
print(f"Image shape: {img.shape}")
print(f"Edge map shape: {edges_sobel.shape}")
print(f"% pixels above threshold: {above_128:.2f}%")
print(f"Feature vector shape: {vec.shape}, L2 norm: {np.linalg.norm(vec):.6f}")
```

If any assertion fails, fix the corresponding module before starting Lecture 4 assignments. Lecture 4 Assignment 3 extends `feature_extractor.py` to handle RGB — it must build on a working base.
