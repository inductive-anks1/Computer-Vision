# Pre-Lecture 11 Revision — Consolidating Lectures 1 to 10

> Complete these before starting Lecture 11 assignments.
> Estimated time: 60 minutes total.

---

## Quick Recall (10 min)

Answer from memory (no notes):

1. Name the 4 branches of the Inception module. What spatial-size constraint must all four satisfy? What axis is used for concatenation?

2. Compute the compute reduction from 1×1 dimensionality reduction:
   - 5×5 conv (32 filters) on (28, 28, 192) input: ??? multiplications
   - 1×1 (16 filters) then 5×5 (32 filters): ??? multiplications
   - Reduction factor: ???×

3. Why is GoogLeNet ~20× smaller than VGG-16 (in parameters) despite being deeper (22 layers vs 16)? Name the two key architectural choices.

4. Where in GoogLeNet are the two auxiliary classifiers attached? Why are they discarded at inference?

---

## Connection Exercise (20 min)

**Connecting Lectures 8 + 9 + 10 (VGG / ResNet / Inception — three solutions to deeper-is-better):**

1. All three architectures use 1×1 convolutions, but for different reasons. Fill in the table:
   ```
   Architecture  | Where 1×1 conv is used        | Purpose
   --------------|-------------------------------|--------------------------------
   VGG-16        | Not used (only 3×3)           | —
   ResNet-50     | In bottleneck blocks          | ???
   InceptionV1   | Before 3×3 and 5×5 in module  | ???
   InceptionV1   | After MaxPool branch          | ???
   ```

2. All three architectures use GlobalAveragePooling (or something close to it) at the head. Why does GAP replace Flatten+Dense in modern architectures? (One sentence.)

3. Vanishing gradients are solved three different ways across these architectures:
   - VGG-16: ??? (limited solution — VGG is shallow enough that it's not severe)
   - InceptionV1: ??? 
   - ResNet: ???
   
   Which solution is used in every modern architecture (ViT, MobileNet, EfficientNet)?

---

## Code Check (30 min)

**Task:** Verify the full pipeline now spans Lectures 4–10 with no broken modules.

```python
import numpy as np
import sys, os
sys.path.insert(0, 'modules')

from feature_extractor import extract_driving_features        # L4
from backbone_v1 import DrivingSceneClassifier                # L5
from augmentation import apply_driving_augmentation           # L6
from lenet_classifier import SignDigitClassifier              # L7
from backbone_v2 import VGGDrivingClassifier                  # L8 — VGG TL
from backbone_v3 import ResNetDrivingBackbone                 # L9 — ResNet TL
from backbone_v4 import InceptionDrivingBackbone              # L10 — Inception TL (NEW)

# Synthetic dashcam frame
frame = np.random.randint(80, 160, (224, 224, 3), dtype=np.uint8)

# Run all 4 backbones on the same frame and compare
v1 = DrivingSceneClassifier()
v1.load('checkpoints/backbone_v1.h5')
r1 = v1.predict(frame[:64, :64, :])

v2 = VGGDrivingClassifier()
v2.load('checkpoints/backbone_v2.h5')
r2 = v2.predict(frame)

v3 = ResNetDrivingBackbone(task='scene')
v3.load('checkpoints/backbone_v3_scene.h5')
r3 = v3.predict(frame)

v4 = InceptionDrivingBackbone()
v4.load('checkpoints/backbone_v4.h5')
r4 = v4.predict(frame)

print(f"backbone_v1 (CNN): {r1['class']} (conf={r1['confidence']:.3f})")
print(f"backbone_v2 (VGG): {r2['class']} (conf={r2['confidence']:.3f})")
print(f"backbone_v3 (ResNet): {r3['class']} (conf={r3['confidence']:.3f})")
print(f"backbone_v4 (Inception): {r4['class']} (conf={r4['confidence']:.3f})")

# Unique to v4: extract multi-scale pyramid features
v4.build_feature_extractor()
pyramid = v4.extract_pyramid_features(frame)
print("\nMulti-scale feature pyramid (Inception-only feature):")
for layer_name, feat in pyramid.items():
    print(f"  {layer_name}: {feat.shape}")
```

**What to check:**
1. All 4 backbones load and predict without errors
2. backbone_v4 can produce its feature pyramid (multi-output model)
3. Confidence scores compare across backbones — typically v3 > v4 > v2 > v1 on clean data, but v4 may be more robust on multi-scale tests

Report any failures and fixes in DONE.md.

**Metric:** All 7 print statements run; pyramid output shows 4 progressively-deeper feature maps with decreasing spatial sizes.
