# Pre-Lecture 10 Revision — Consolidating Lectures 1 to 9

> Complete these before starting Lecture 10 assignments.
> Estimated time: 60 minutes total.

---

## Quick Recall (10 min)

Answer from memory (no notes):

1. What is the degradation problem? Write one sentence. Why is it NOT overfitting?

2. Write the residual block output formula. Why is `F(x)` called a "residual"?

3. ResNet-50 has how many total layers? Show the layer count: `1 + ___ + ___ + ___ + ___ + 1 = 50`.

4. When do you need a projection shortcut instead of an identity shortcut? What are the two methods (from the class slides) to handle dimension mismatch?

---

## Connection Exercise (20 min)

**Connecting Lectures 3 + 8 + 9 (Output Size Formula × VGG × ResNet):**

1. The projection shortcut in ResNet uses a 1×1 conv with stride=2.
   - Input shape: (56, 56, 64)
   - Conv: kernel=1×1, filters=256, stride=2, padding=valid
   - Use the output size formula from Lecture 3: `floor((n + 2p - k) / s) + 1`
   - Compute: output H = ___, output W = ___, output C = ___
   - Final shortcut shape: (__, __, 256)

2. VGGNet-16 (Lecture 8) uses 5 stages of [Conv × 2-3 + Pool]. Each pool halves spatial size. ResNet-50 uses 4 stages of bottleneck blocks where stride=2 in the first block of stages 2-4. Both start at 224×224 and end at 7×7.
   - VGG: 224 → 112 → 56 → 28 → 14 → 7 (5 halvings)
   - ResNet: 224 →(stride-2 conv) 112 →(maxpool) 56 →(stride-2 block) 28 →(stride-2 block) 14 →(stride-2 block) 7 (also 5 halvings)
   - Both networks produce a (7, 7, ?) feature map before their classification head. What is `?` for each?

3. VGGNet uses Flatten+Dense. ResNet uses GAP. For a (7,7,512) VGG output vs (7,7,2048) ResNet-50 output:
   - VGG FC6 params: (7×7×512+1) × 4096 = ___
   - ResNet Dense params: (2048+1) × 4 = ___
   - Why does ResNet's head have so few parameters despite deeper features?

---

## Code Check (30 min)

**Task:** Run the full pipeline stack through Lectures 4–9 on a synthetic input:

```python
import numpy as np
import sys, os
sys.path.insert(0, 'modules')

from feature_extractor import extract_driving_features        # L4
from backbone_v1 import DrivingSceneClassifier                # L5
from augmentation import apply_driving_augmentation           # L6
from lenet_classifier import SignDigitClassifier              # L7
from backbone_v2 import VGGDrivingClassifier                  # L8
from backbone_v3 import ResNetDrivingBackbone                 # L9 (NEW)

# Synthetic 224×224 dashcam frame
frame = np.random.randint(80, 160, (224, 224, 3), dtype=np.uint8)
# Synthetic 32×32 sign crop
sign = np.random.randint(100, 200, (32, 32, 3), dtype=np.uint8)

# Run all 5 modules
feats = extract_driving_features(frame[:64, :64, :])  # L4 expects 64×64
print(f"L4 features: {feats.shape}")

v1 = DrivingSceneClassifier(); v1.load('checkpoints/backbone_v1.h5')
print(f"L5 scene: {v1.predict(frame[:64,:64,:])['class']}")

aug = apply_driving_augmentation(frame[:64, :64, :], ('brightness', 'fog'))
print(f"L6 augmented mean: {aug.mean():.2f}")

sign_clf = SignDigitClassifier(); sign_clf.load('checkpoints/lenet_sign_classifier.h5')
print(f"L7 sign: {sign_clf.predict(sign)['speed_limit']} km/h")

v2 = VGGDrivingClassifier(); v2.load('checkpoints/backbone_v2.h5')
print(f"L8 scene (VGG): {v2.predict(frame)['class']}")

v3 = ResNetDrivingBackbone(task='scene'); v3.load('checkpoints/backbone_v3_scene.h5')
print(f"L9 scene (ResNet): {v3.predict(frame)['class']}")

# Final: did VGG and ResNet agree on the scene?
r_v2 = v2.predict(frame)
r_v3 = v3.predict(frame)
print(f"\nVGG vs ResNet agreement: {r_v2['class'] == r_v3['class']}")
print(f"VGG confidence: {r_v2['confidence']:.3f}")
print(f"ResNet confidence: {r_v3['confidence']:.3f}")
```

**What to check:**
1. All 6 modules load and run without errors
2. Print whether VGG and ResNet agree on the scene class
3. Which model has higher confidence? (ResNet should, if fine-tuning worked)

Report any failures and your fixes in DONE.md.

**Metric:** All 6 print statements run without errors.
