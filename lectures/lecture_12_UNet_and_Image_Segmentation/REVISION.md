# Pre-Lecture 13 Revision — Consolidating Lectures 1 to 12

> Complete these before starting Lecture 13 assignments.
> Estimated time: 60 minutes total.

---

## Quick Recall (10 min)

Answer from memory (no notes):

1. Sketch the U-Net architecture in 5 lines:
   - Number of encoder levels: ___
   - Direction at each level: down-arrow (___), right-arrow (___)
   - Bottleneck spatial size for 128×128 input: ___
   - Number of decoder levels: ___
   - Type of skip connection used: ADD or CONCAT? ___

2. Why does U-Net use CONCATENATION for skip connections instead of ADDITION (like ResNet)? One sentence.

3. Write the IoU formula. Why is IoU better than pixel accuracy for evaluating segmentation?

4. For a 4-class segmentation task on a 128×128×3 input:
   - Output shape: ___
   - Loss function: ___
   - Number of softmax values per image: ___

---

## Connection Exercise (20 min)

**Connecting Lectures 9 + 11 + 12 (ResNet skip + Conv2DTranspose + U-Net):**

1. ResNet's skip connection (Lecture 9): `output = F(x) + x`. The two tensors must have the SAME shape, same channel count.

   U-Net's skip connection (Lecture 12): `output = concat([F(x), x], axis=channels)`. The two tensors must have the same (H, W) but DIFFERENT channel counts are fine.

   For a use case where you need to ADD features from two paths but they have different channel counts (e.g., 64 channels skip + 128 channels main path), what's the right design choice?

2. U-Net's decoder uses Conv2DTranspose (Lecture 11) with stride=2 to upsample. Compute the output shape:
   - Input: `(8, 8, 1024)` (the bottleneck output of U-Net for 128×128 input)
   - Conv2DTranspose(filters=512, kernel=2, stride=2, padding='same')
   - Output: `(__, __, __)`?

3. In the GAN generator from Lecture 11, Conv2DTranspose UPSAMPLES from noise to image. In U-Net's decoder, Conv2DTranspose UPSAMPLES from bottleneck features to image-resolution masks. What's structurally different about these two uses?

**Connecting Lectures 5-10 + 12 (Classification backbones → Segmentation):**

Modern segmentation networks (called "U-Net++", "Smp U-Net", "DeepLabV3+") use PRE-TRAINED classification backbones (VGG, ResNet, Inception) as the U-Net encoder. Why?
- (Hint: encoders need to learn good features; ImageNet pretraining provides them for free)
- For your `modules/segmentor.py` (Assignment 3), how would you modify it to use a frozen ResNet50 (from Lecture 9) as the encoder?

---

## Code Check (30 min)

**Task:** Verify the full perception pipeline now includes segmentation:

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
from synthetic_data_gen import SyntheticDashcamGenerator      # L11
from segmentor import DrivingSegmentor                        # L12 (NEW)

# Synthetic dashcam frame
frame = np.random.randint(80, 160, (256, 256, 3), dtype=np.uint8)

# Run segmentation
seg = DrivingSegmentor()
seg.load('checkpoints/segmentor.h5')
mask = seg.predict_mask(frame)
print(f"Segmentation mask: shape={mask.shape}, classes={np.unique(mask)}")

# Visualize
overlay = seg.visualize(frame, alpha=0.5)
print(f"Overlay image: shape={overlay.shape}, dtype={overlay.dtype}")

# Compute per-class pixel count
print("Class distribution in this frame:")
for cls_idx, cls_name in enumerate(seg.CLASSES):
    pct = 100 * (mask == cls_idx).sum() / mask.size
    print(f"  {cls_name}: {pct:.2f}%")

# Run scene classifier ALSO on the same frame (for cross-validation)
v3 = ResNetDrivingBackbone(task='scene')
v3.load('checkpoints/backbone_v3_scene.h5')
scene_result = v3.predict(frame)
print(f"\nbackbone_v3 scene class: {scene_result['class']} ({scene_result['confidence']:.3f})")
print("(Does the scene class match the dominant segmentation class?)")
```

**What to check:**
1. `segmentor.predict_mask()` returns an integer mask at the input's original resolution (256×256 in this case, not 128×128)
2. `segmentor.visualize()` returns a colored BGR overlay
3. Class distribution sums to ~100%
4. Scene classifier and segmentor make consistent predictions (e.g., night scene → most pixels classified as dark/road)

Report any module that fails and how you fixed it in DONE.md.

**Metric:** All print statements run successfully. The segmentor produces a usable mask that aligns with what the classifier says.
