# Pre-Lecture 8 Revision — Consolidating Lectures 1 to 7

> Complete these before starting Lecture 8 assignments.
> Estimated time: 60 minutes total.

---

## Quick Recall (10 min)

Answer from memory (no notes):

1. Write the complete parameter count table for LeNet-5 — every layer, formula, and result. Then sum them. Target: ~61,706.

2. AlexNet has a layer with 37.7M parameters. Which layer is it? Why does it have so many? What does this tell you about using Flatten vs GlobalAveragePooling?

3. AlexNet introduced 5 innovations over LeNet. Name all 5. Which one is still used in virtually every modern network? Which one was abandoned within 2 years?

---

## Connection Exercise (20 min)

**Connecting Lectures 3 + 5 + 7 (Receptive Field × Architecture × Classification):**

In Lecture 3 you computed the receptive field formula: `RF_new = RF_prev + (k-1) × stride_product`.

1. Compute the receptive field of a neuron in AlexNet's Conv5 output with respect to the 224×224 input. Use these layers in order:
   - Conv1: k=11, s=4
   - MaxPool1: k=3, s=2
   - Conv2: k=5, s=1
   - MaxPool2: k=3, s=2
   - Conv3: k=3, s=1
   - Conv4: k=3, s=1
   - Conv5: k=3, s=1

2. For your `backbone_v1.py` (from Lecture 5), with 4× [Conv(3×3) + MaxPool(2×2)] on 64×64 input: what is the receptive field of the last conv layer's neurons? Is it larger or smaller than the full input?

3. LeNet uses 5×5 kernels throughout. AlexNet transitions from 11×11 → 5×5 → 3×3 as it goes deeper. Why does this make sense in terms of what each layer should be detecting?

---

## Code Check (30 min)

**Task:** Verify your full pipeline stack from Lectures 4–7 runs cleanly on a synthetic input:

```python
import numpy as np
import sys, os
sys.path.insert(0, 'modules')

from feature_extractor import extract_driving_features     # Lecture 4
from backbone_v1 import DrivingSceneClassifier             # Lecture 5
from augmentation import apply_driving_augmentation        # Lecture 6
from lenet_classifier import SignDigitClassifier           # Lecture 7 (NEW)

# Synthetic dashcam frame
frame = np.zeros((64, 64, 3), dtype=np.uint8)
frame[:, :, 0] = 100; frame[:, :, 1] = 110; frame[:, :, 2] = 120

# Synthetic speed-limit sign crop (32×32 grayscale patch)
sign_crop = np.random.randint(80, 200, (32, 32, 3), dtype=np.uint8)

# L4: feature extraction
feats = extract_driving_features(frame)
print(f"L4 features: {feats.shape}")

# L5: scene classification
scene_clf = DrivingSceneClassifier()
scene_clf.load('checkpoints/backbone_v1.h5')
scene = scene_clf.predict(frame)
print(f"L5 scene: {scene['class']} ({scene['confidence']:.3f})")

# L6: augment the frame
aug = apply_driving_augmentation(frame, ('brightness', 'shadow'))
print(f"L6 aug mean: {aug.mean():.2f}")

# L7: sign digit classification
sign_clf = SignDigitClassifier()
sign_clf.load('checkpoints/lenet_sign_classifier.h5')
sign = sign_clf.predict(sign_crop)
print(f"L7 sign: {sign['speed_limit']} km/h ({sign['confidence']:.3f})")
```

All 4 modules must import and produce sensible output. Fix any module that fails before Lecture 8. Report what failed and what you fixed in DONE.md.

**Metric:** All 4 print statements must run without errors. The pipeline from Lecture 4 through Lecture 7 must work as an integrated stack.
