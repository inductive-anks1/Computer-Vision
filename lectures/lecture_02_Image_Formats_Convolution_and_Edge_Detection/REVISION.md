# Pre-Lecture 2 Revision — Consolidating Lecture 1
### Complete before starting Lecture 2 assignments

---

## Quick Recall (10 min)
*Answer from memory — no notes. Write answers before checking.*

1. What is the shape of a colour image loaded with `cv2.imread()`? What does each dimension represent?
2. OpenCV loads images in which colour order — RGB or BGR? Why does this matter?
3. What are the exact weight values in the grayscale conversion formula, and why are they not equal (1/3 each)?

---

## Connection Exercise (20 min)

**Linking Lecture 1 → Lecture 2:**

In Lecture 1 you learned that V1 of the visual cortex detects oriented edges. In Lecture 2 you learned that the Sobel kernel detects oriented edges using convolution.

Answer this in writing (3–5 sentences):

*"A Sobel kernel is a handcrafted approximation of what the V1 simple cells do. In a CNN, no one hardcodes the Sobel values — instead the network learns them from data. If you train a CNN on images and inspect the first-layer filters, what would you expect them to look like, and why? How does this connect the neuroscience from Lecture 1 to the convolution operation from Lecture 2?"*

---

## Code Check (30 min)

This checks that your Lecture 1 `data_loader.py` still works before you start building on top of it.

```python
# Run this — if it works cleanly, you are ready for Lecture 2 assignments
import sys
sys.path.insert(0, 'path/to/Vision-Domain')  # adjust path

from modules.data_loader import load_image, to_rgb, to_grayscale, normalize, get_stats

# Test on any image you have
img = load_image('data/raw/your_image.jpg')
rgb = to_rgb(img)
gray = to_grayscale(img)
norm = normalize(img)
stats = get_stats(img)

# Verify outputs
assert img.dtype == 'uint8',        f"load_image should return uint8, got {img.dtype}"
assert rgb.shape == img.shape,      f"to_rgb should preserve shape"
assert len(gray.shape) == 2,        f"to_grayscale should return 2D array"
assert norm.dtype == 'float32',     f"normalize should return float32"
assert norm.max() <= 1.0,           f"normalize max should be <= 1.0"
assert 'B' in stats,                f"get_stats should return B, G, R keys"

print("All checks passed. data_loader.py is working correctly.")
print(f"Image shape: {img.shape}")
print(f"Stats: {stats}")
```

If any assertion fails, fix `data_loader.py` before proceeding. Lecture 2 assignments import from it.
