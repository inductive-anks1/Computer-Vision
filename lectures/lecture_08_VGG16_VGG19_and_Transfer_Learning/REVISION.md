# Pre-Lecture 9 Revision — Consolidating Lectures 1 to 8

> Complete these before starting Lecture 9 assignments.
> Estimated time: 60 minutes total.

---

## Quick Recall (10 min)

Answer from memory (no notes):

1. Why does VGGNet use only 3×3 kernels? Write the parameter comparison: two 3×3 layers vs one 5×5 layer (with the math). What is the other benefit besides fewer parameters?

2. VGG16 has ~138.4M parameters. How many are in the convolutional blocks? How many are in the FC head? What does this tell you about the Flatten bottleneck?

3. Name the three transfer learning strategies and the dataset size condition for each (small / medium / large). What learning rate rule applies during fine-tuning?

---

## Connection Exercise (20 min)

**Connecting Lectures 4 + 7 + 8 (Parameter Counting × AlexNet × VGG):**

1. Compute the parameter count for Block 4 of VGG16:
   - Conv4_1: `Conv2D(512, 3×3)` receiving input with 256 channels
   - Conv4_2: `Conv2D(512, 3×3)` receiving 512 channels
   - Conv4_3: `Conv2D(512, 3×3)` receiving 512 channels
   - Show each formula and sum.

2. AlexNet's Conv3 layer is `Conv2D(384, 3×3)` receiving 256 channels. VGG16's Block 3 uses `Conv2D(256, 3×3)` receiving 128/256 channels. Compare the parameter efficiency (params per filter) of these two approaches for the same receptive field depth.

3. Both AlexNet and VGG16 end with FC layers (`Dense(4096)`). AlexNet's FC6 receives a `9×9×256=20,736` flatten vector (after 5 blocks on 224×224). VGG16's FC6 receives `7×7×512=25,088`. Which FC6 is larger? Why does modern architecture design eliminate FC layers entirely?

---

## Code Check (30 min)

**Task:** Extend your pipeline with backbone_v2 and verify the full stack:

```python
import numpy as np
import sys, os
sys.path.insert(0, 'modules')
import cv2

from feature_extractor import extract_driving_features     # L4
from backbone_v1 import DrivingSceneClassifier             # L5
from augmentation import apply_driving_augmentation        # L6
from lenet_classifier import SignDigitClassifier           # L7
from backbone_v2 import VGGDrivingClassifier               # L8 (NEW)

# Synthetic scene
frame = np.random.randint(80, 180, (224, 224, 3), dtype=np.uint8)

# L5 scene classification (fast, lightweight)
v1 = DrivingSceneClassifier()
v1.load('checkpoints/backbone_v1.h5')
res_v1 = v1.predict(frame)

# L8 scene classification (VGG, accurate)
v2 = VGGDrivingClassifier()
v2.load('checkpoints/backbone_v2.h5')
res_v2 = v2.predict(frame)

print(f"backbone_v1: {res_v1['class']} ({res_v1['confidence']:.3f})")
print(f"backbone_v2: {res_v2['class']} ({res_v2['confidence']:.3f})")
print(f"Agreement: {res_v1['class'] == res_v2['class']}")
```

**What to check:**
1. Both models predict without errors
2. Print whether they agree on the scene class
3. backbone_v2 should have higher confidence if transfer learning worked well

Report in DONE.md: Do both models agree? Which has higher confidence? What does disagreement mean for a real system?

**Metric:** Both print statements run; agreement status printed.
