# Pre-Lecture 12 Revision — Consolidating Lectures 1 to 11

> Complete these before starting Lecture 12 assignments.
> Estimated time: 60 minutes total.

---

## Quick Recall (10 min)

Answer from memory (no notes):

1. Write the Conv2DTranspose output size formula. Compute `H_out` for input H=7, stride=2, padding=2, kernel=5, output_padding=0.

2. State the generator loss and discriminator loss in vanilla GAN. (Use `BCE` notation. Two lines.)

3. At the global optimum of GAN training, what does the discriminator output for every input? Why is this the right "winning condition"?

4. List 3 architectural choices that make the class notebook's generator stable (i.e., 3 things that prevent training collapse).

---

## Connection Exercise (20 min)

**Connecting Lectures 6 + 11 (augmentation + GAN-generated synthetic data):**

In Lecture 6, you built `modules/augmentation.py` with hand-coded transforms (rain, fog, shadow). In Lecture 11, you'll build `modules/synthetic_data_gen.py` with a GAN that LEARNS the data distribution.

1. List ONE thing hand-coded augmentation does BETTER than a GAN.
2. List ONE thing a GAN does BETTER than hand-coded augmentation.
3. For training a robust pedestrian detector, would you use augmentation, GAN-generated data, or both? Justify.

**Connecting Lectures 3 + 11 (Conv2D output formula vs Conv2DTranspose):**

The Conv2D output formula (Lecture 3) is `H_out = floor((H_in + 2p − k) / s) + 1`.
The Conv2DTranspose formula is `H_out = (H_in − 1) × s − 2p + k`.

Demonstrate that these are INVERSES. Take H_in=7, k=5, p=2 (same), s=2:
- Conv2D output: `floor((7 + 4 − 5) / 2) + 1 = floor(3) + 1 = 4`
- Conv2DTranspose of a 4-pixel input: `(4 − 1) × 2 − 4 + 5 = ???`
- Do you recover 7? (If not exactly, explain the off-by-one issue.)

**Connecting Lectures 10 + 11 (1×1 conv vs Conv2DTranspose):**

InceptionV1 uses 1×1 conv for DIMENSIONALITY REDUCTION (Lecture 10). Conv2DTranspose UPSAMPLES (Lecture 11). Both change tensor shapes without spatial filtering. Compare:
- 1×1 conv: changes channels, preserves H/W
- Conv2DTranspose: changes H/W (and optionally channels)

Why don't we ever use Conv2DTranspose for dimensionality reduction or 1×1 conv for upsampling?

---

## Code Check (30 min)

**Task:** Verify the full pipeline now includes a generative component:

```python
import numpy as np
import sys, os
sys.path.insert(0, 'modules')

from feature_extractor import extract_driving_features        # L4
from backbone_v1 import DrivingSceneClassifier                # L5
from augmentation import apply_driving_augmentation           # L6
from lenet_classifier import SignDigitClassifier              # L7
from backbone_v2 import VGGDrivingClassifier                  # L8
from backbone_v3 import ResNetDrivingBackbone                 # L9
from backbone_v4 import InceptionDrivingBackbone              # L10
from synthetic_data_gen import SyntheticDashcamGenerator      # L11 (NEW)

# Synthetic dashcam frame
frame = np.random.randint(80, 160, (224, 224, 3), dtype=np.uint8)

# Generate synthetic patches via GAN
gen = SyntheticDashcamGenerator()
gen.load('checkpoints/synthetic_dashcam_gen.h5')
synthetic_batch = gen.generate(n_samples=4)
print(f"GAN synthetic batch: shape={synthetic_batch.shape}, range=[{synthetic_batch.min():.3f}, {synthetic_batch.max():.3f}]")

# Run all 4 backbones on the real frame
v1 = DrivingSceneClassifier(); v1.load('checkpoints/backbone_v1.h5')
v2 = VGGDrivingClassifier();   v2.load('checkpoints/backbone_v2.h5')
v3 = ResNetDrivingBackbone(task='scene'); v3.load('checkpoints/backbone_v3_scene.h5')
v4 = InceptionDrivingBackbone(); v4.load('checkpoints/backbone_v4.h5')

for name, model in [('v1', v1), ('v2', v2), ('v3', v3), ('v4', v4)]:
    if name == 'v1':
        r = model.predict(frame[:64, :64, :])
    else:
        r = model.predict(frame)
    print(f"backbone_{name}: {r['class']} (conf={r['confidence']:.3f})")
```

**What to check:**
1. All 5 modules load and execute without errors
2. The GAN generates patches in the expected shape and value range `[0, 1]`
3. All 4 backbones produce predictions

Report any failures and fixes in DONE.md.

**Metric:** All 6+ print statements run without errors.
