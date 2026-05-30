# Pre-Lecture 6 Revision — Consolidating Lectures 1 to 5

> Complete these before starting Lecture 6 assignments.
> Estimated time: 60 minutes total.

---

## Quick Recall (10 min)

Answer from memory (no looking at notes):

1. Write the formula for the output size of a convolutional layer with input size `n`, kernel size `k`, padding `p`, and stride `s`.

2. A Conv2D(64, 3×3) layer receives a `(28, 28, 32)` feature map. How many trainable parameters does this layer have? Show your working.

3. In `ImageDataGenerator`, why do you set `rescale=1./255`? What would happen if you forgot?

---

## Connection Exercise (20 min)

**Connecting Lectures 3 + 5:**

You built a 4-block CNN in Lecture 5 that produces a `7×7×128` feature map before flattening. In Lecture 3 you learned about receptive field — the region of the original input that influences a single output value.

1. For the 4-block CNN with architecture `[Conv(3×3), Pool(2×2)] × 4`:
   - Compute the receptive field of a single neuron in the final `7×7×128` feature map with respect to the original `150×150` input.
   - Hint: use the formula `RF_new = RF_prev + (k-1) × stride_product` for each layer.

2. Does a larger receptive field mean the final feature map captures more global or more local information?

3. In your `backbone_v1.py` (4 classes, 64×64 input), what is the receptive field of the final conv layer? Is it larger or smaller than the whole input? What does that mean for the network's ability to classify scene types?

---

## Code Check (30 min)

**Task:** Run your `feature_extractor.py` (built in Lecture 4, Assignment 3) on a synthetic dashcam image AND your `backbone_v1.py` (built in Lecture 5, Assignment 3) on the same image.

```python
import numpy as np
import sys
sys.path.insert(0, 'modules')

from feature_extractor import extract_driving_features
from backbone_v1 import DrivingSceneClassifier

# Synthetic night highway scene
img = np.zeros((64, 64, 3), dtype=np.uint8)
img[30:35, :, :] = 200  # lane marking (bright horizontal stripe)
img[:, :, 2] = np.random.randint(0, 30, (64, 64))  # faint red taillights

# Run Lecture 4 output
feats = extract_driving_features(img)
print(f"feature_extractor output: {feats.shape}")

# Run Lecture 5 output
clf = DrivingSceneClassifier()
clf.load('checkpoints/backbone_v1.h5')
result = clf.predict(img)
print(f"backbone_v1 prediction: {result}")
```

**What to check:**
1. Does `feature_extractor.py` import and run without errors?
2. Does `backbone_v1.py` load and predict without errors?
3. Do the outputs make sense? (feature maps non-zero, prediction confidence > 0.5 for some class)

If either module fails, fix it before Lecture 6. Report the error and fix in DONE.md.

**Metric:** Print both outputs. Both must run without errors.
