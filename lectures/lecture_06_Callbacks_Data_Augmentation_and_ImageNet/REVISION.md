# Pre-Lecture 7 Revision — Consolidating Lectures 1 to 6

> Complete these before starting Lecture 7 assignments.
> Estimated time: 60 minutes total.

---

## Quick Recall (10 min)

Answer from memory (no notes):

1. What are the 4 Keras callbacks introduced in Lecture 6? Write the class name and the single most important parameter for each.

2. In ReduceLROnPlateau with `factor=0.2` and starting LR = 0.001:
   - What is the LR after the first reduction?
   - What is it after the second?
   - If `min_lr=0.0001`, at what point does reduction stop?

3. A Conv2D(64, 3×3) layer is followed by `horizontal_flip=True` augmentation. How many trainable parameters does the Conv2D layer have if its input is a `(32, 32, 32)` feature map? (Use the formula from Lecture 4.)

---

## Connection Exercise (20 min)

**Connecting Lectures 3 + 6 (Convolution + Augmentation):**

Rain simulation (Assignment 3) applies a vertical motion blur using a kernel — this is convolution from Lecture 3 inside augmentation from Lecture 6.

1. Write a 5×1 vertical motion blur kernel (a column vector of 1/5 repeated 5 times). What does convolving this with a rain streak image do to the streaks?

2. In Lecture 3, you implemented `convolve2d(image, kernel, padding='same', stride=1)`. Could you use that function to apply the motion blur? What padding is required to keep the output the same size as the input?

3. Design a "fog" kernel — a 5×5 kernel where all values are 1/25. What does this kernel do when convolved with an image? How is this related to the `add_fog()` function in Assignment 3?

---

## Code Check (30 min)

**Task:** Run a complete pipeline check: Lecture 4 → Lecture 5 → Lecture 6.

```python
import numpy as np
import sys, os
sys.path.insert(0, 'modules')

from feature_extractor import extract_driving_features   # Lecture 4
from backbone_v1 import DrivingSceneClassifier           # Lecture 5
from augmentation import apply_driving_augmentation      # Lecture 6

# Synthetic dashcam frame: day highway
img = np.zeros((64, 64, 3), dtype=np.uint8)
img[:, :, 0] = 130; img[:, :, 1] = 140; img[:, :, 2] = 150  # grey road
img[28:32, :, :] = 220  # lane marking

# Lecture 6: augment the frame
aug_img = apply_driving_augmentation(img, augmentations=('brightness', 'shadow'))
print(f"Before augmentation: mean={img.mean():.2f}")
print(f"After augmentation:  mean={aug_img.mean():.2f}")

# Lecture 4: extract features from the augmented frame
feats = extract_driving_features(aug_img)
print(f"feature_extractor output shape: {feats.shape}")

# Lecture 5: classify the augmented frame
clf = DrivingSceneClassifier()
clf.load('checkpoints/backbone_v1.h5')
result = clf.predict(aug_img)
print(f"backbone_v1 prediction: {result['class']} ({result['confidence']:.3f})")
```

**What to check:**
1. `apply_driving_augmentation` runs without errors and actually changes the pixel mean
2. `extract_driving_features` runs on the augmented image
3. `backbone_v1` predicts on the augmented image with a confidence > 0.4

Fix any module that fails before Lecture 7. Report the error and fix in DONE.md.

**Metric:** All three print statements must produce sensible values (non-zero, correct shapes).
