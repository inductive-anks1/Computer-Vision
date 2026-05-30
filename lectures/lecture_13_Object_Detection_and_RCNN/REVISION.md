# Pre-Lecture 13 Revision — Consolidating Lectures 4 to 12

> Complete BEFORE starting Lecture 13 assignments. ~70 min total. This is the gate that proves your earlier work didn't decay.

---

## Quick Recall (10 min)

Answer these in your head or in a notebook — no looking at notes.

1. (Lec 5) What four things does `Conv2D(filters=64, kernel_size=3, padding='same')` produce in terms of output spatial dimensions and parameter count when fed a 32×32×3 input?
2. (Lec 7) Why was `use_bias=False` paired with `BatchNormalization` in the LeNet/AlexNet builds?
3. (Lec 8) In transfer learning with VGG16, what are the **two stages** of training and what is the learning rate ratio between them?
4. (Lec 9) Describe the difference between a basic ResNet block and a bottleneck block in one sentence each.
5. (Lec 10) What three branches does the Inception module have and what does the 1×1 conv do in each?
6. (Lec 11) Why does the GAN generator use a `tanh` activation and the discriminator output `logits=True`?
7. (Lec 12) What is the difference between the output shape of a binary segmentor and a multi-class segmentor?
8. (Lec 13 preview) For a 600×400 image scanned by sliding windows of size 64×64, 128×128, and 256×256 with stride 16 — roughly how many windows total? (No arithmetic in head needed; just an order of magnitude.)

---

## Connection Exercise (20 min)

Pick the right answer and **justify it in 2-3 sentences**.

### Q1 — Backbone choice for detection
You can plug any of your backbones into the detector you'll build in Lec 13:
- `backbone_v1` (custom 4-block CNN, Lec 5–6)
- `backbone_v2` (VGG16 transfer, Lec 8)
- `backbone_v3` (ResNet, Lec 9)
- `backbone_v4` (Inception multi-scale, Lec 10)

Which would you pick to build a **Faster-R-CNN-style** detector for *small distant pedestrians* (60×30 pixels), and why? Reference the actual properties of the backbone (receptive field, multi-scale features, parameter count).

### Q2 — Loss-design parallel
The GAN training loop in Lec 11 used **two GradientTapes, two optimizers, two losses** to train two heads jointly. Faster R-CNN's training uses a *single multi-task loss* (classification + bbox regression). Why does R-CNN not need two tapes? Hint: think about whether the heads compete or cooperate.

### Q3 — Segmentation + Detection together
Sketch a forward path for a single dashcam frame through **(Lec 12 segmentor) AND (Lec 13 detector)** combined. Where do the two outputs meet? How would you use the segmentor's `road` mask to filter the detector's car boxes (e.g. drop cars that are entirely off-road)?

---

## Code Check (30 min)

Open a fresh terminal in the repo root. Run the following in order. Every step must produce a number or visible artefact.

```bash
# 1. Stack still imports
python -c "from modules.backbone_v3 import ResNetDrivingBackbone; print('ResNet OK')"
python -c "from modules.segmentor import DrivingSegmentor; print('Segmentor OK')"
python -c "from modules.synthetic_data_gen import SyntheticDashcamGenerator; print('GAN OK')"
python -c "from modules.augmentation import driving_augment_pipeline; print('Aug OK')"

# 2. ResNet backbone produces sensible feature shape for 224x224 input
python -c "
import numpy as np
from modules.backbone_v3 import ResNetDrivingBackbone
b = ResNetDrivingBackbone(task='scene')
b.build_model()
x = np.random.rand(1, 224, 224, 3).astype('float32')
y = b.model.predict(x)
print('ResNet output shape:', y.shape, '| total params:', b.model.count_params())
"

# 3. Segmentor returns a mask at original resolution
python -c "
import numpy as np
from modules.segmentor import DrivingSegmentor
s = DrivingSegmentor()
s.build_model()
img = (np.random.rand(360, 640, 3) * 255).astype('uint8')
mask = s.predict_mask(img)
assert mask.shape == (360, 640), mask.shape
print('Segmentor mask shape:', mask.shape, 'unique classes:', np.unique(mask).tolist())
"
```

If any of those fail, **stop here** and fix the module before starting Lec 13 assignments. A broken stack will be twice as broken once you add the detector on top.

---

## Cross-lecture exercise (the gate)

**Write ~150 words on this:** how does the IoU you'll use everywhere in Lec 13 (proposal labelling, NMS, mAP, anchor labelling) relate to the IoU you used in Lec 12 for segmentation? Are the formulas literally the same? When should you use box IoU vs. mask IoU? Is there a case where two cars in the same dashcam frame would have high box-IoU but low mask-IoU? Sketch one.

Submit this written response in `lectures/lecture_13/DONE.md` under `## Pre-revision response`.
