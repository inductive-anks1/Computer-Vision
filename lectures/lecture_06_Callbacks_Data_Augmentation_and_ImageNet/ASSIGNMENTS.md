# Lecture 6 — Assignments: Callbacks, Data Augmentation, and ImageNet

> Gate rule: all 4 assignments submitted before Lecture 7 opens.
> Every assignment must produce a measurable numeric output — no vague text in DONE.md.
> Domain: self-driving car throughout.
> Intentional concept mixing: each assignment draws on Lectures 2–5 in addition to Lecture 6.

---

## Assignment 1 — Reproduce: Full Callback Stack on Driving Scene Classifier

**Type:** Reproduce from scratch  
**Prior concepts:** Lecture 5 (backbone_v1 architecture, model.fit(), training curves)

### Task

Re-train your `DrivingSceneClassifier` from Lecture 5 with all 4 callbacks wired up. Compare two training runs — one with callbacks, one without — and measure the difference.

**Required callback configuration:**
```python
callbacks = [
    ModelCheckpoint(
        filepath="checkpoints/backbone_v1_cb.{epoch:02d}-{val_loss:.4f}.keras",
        save_best_only=True, monitor='val_loss', mode='min', verbose=1
    ),
    EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True, verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss', factor=0.2, patience=3, min_lr=1e-5, verbose=1
    ),
    TensorBoard(
        log_dir="logs/lec06_a1/" + datetime.now().strftime("%Y%m%d-%H%M%S"),
        histogram_freq=1
    ),
]
```

**Training run A:** Train for max 50 epochs, NO callbacks (just `model.fit()`).  
**Training run B:** Same model, same data, max 50 epochs, with all 4 callbacks above.

**Required output:**
1. Printed comparison table:
   ```
   Run          | Epochs Run | Final Val Acc | Best Val Acc | Stopped Early?
   -------------|------------|---------------|--------------|---------------
   No callbacks | 50         | 0.XXXX        | 0.XXXX       | No
   With callbacks | XX       | 0.XXXX        | 0.XXXX       | Yes/No
   ```
2. List the filenames of checkpoints saved (from the `checkpoints/` folder)
3. Print the learning rate at each epoch it was reduced (from TensorBoard or history logs)

**Metric to report in DONE.md:** Epochs run by early stopping; best val_accuracy from checkpoint; how many times LR was reduced.

---

## Assignment 2 — Modify & Experiment: Augmentation Ablation Study

**Type:** Modify and measure  
**Prior concepts:** Lecture 5 (training pipeline, val_accuracy), Lecture 2 (pixel values and normalization), Lecture 4 (RGB channels)

### Task

Run 5 training experiments with progressively more augmentation. For each, train for 20 epochs on the same 4-class driving dataset (from Lecture 5 Assignment 1/3). Report val_accuracy.

**Experiment configurations:**

| Exp | Configuration |
|-----|--------------|
| A | `rescale=1./255` only (baseline — no augmentation) |
| B | + `horizontal_flip=True` |
| C | + `rotation_range=10` |
| D | + `width_shift_range=0.1, height_shift_range=0.1, zoom_range=0.1` |
| E | All of the above + `shear_range=0.1, brightness_range=[0.6, 1.4]` |

**Brightness range** is especially relevant for self-driving (day/night variation in the R/G/B channels — connects to Lecture 4's understanding of what RGB channels encode).

**Required output:** A printed table:
```
Experiment | Augmentations                 | Train Acc | Val Acc | Gap (overfit)
-----------|-------------------------------|-----------|---------|---------------
A          | none                          | 0.XX      | 0.XX    | 0.XX
B          | +h_flip                       | 0.XX      | 0.XX    | 0.XX
C          | +rotation                     | 0.XX      | 0.XX    | 0.XX
D          | +shift+zoom                   | 0.XX      | 0.XX    | 0.XX
E          | full stack                    | 0.XX      | 0.XX    | 0.XX
```
The "Gap" column = train_acc − val_acc. A smaller gap means less overfitting.

**Answer in comments:**
1. Which augmentation reduced overfitting (gap) the most?
2. Did augmentation ever *hurt* val_accuracy? Why might that happen?
3. Which augmentation would you disable for traffic sign classification? Why?

**Metric to report in DONE.md:** The full table; the augmentation set with the best val_accuracy.

---

## Assignment 3 — Pipeline: Build `modules/augmentation.py`

**Type:** Integrate into the self-driving pipeline  
**Prior concepts:** Lecture 2 (pixel manipulation, image arrays), Lecture 3 (convolution kernels for blur), Lecture 4 (BGR/RGB channel operations), Lecture 5 (data pipeline integration)

### Task

Build a **self-driving-specific augmentation module** from scratch using NumPy and OpenCV only — no Keras. These are domain-relevant augmentations that ImageDataGenerator does not natively support.

```python
# modules/augmentation.py

import numpy as np
import cv2

def add_rain(image_bgr, intensity=0.3):
    """
    Simulate rain on a driving image.
    Implementation: add random vertical streaks (bright lines), 
    then apply a slight vertical motion blur using a kernel from Lecture 3.
    
    intensity: float [0,1] — controls number and opacity of streaks
    Returns: augmented BGR image (same shape, uint8)
    """
    ...

def add_brightness_jitter(image_bgr, low=0.5, high=1.5):
    """
    Randomly adjust brightness (simulate day/night, tunnels, sunlight).
    Implementation: convert to HSV, scale V channel by random factor in [low, high].
    Clip to [0, 255].
    Returns: augmented BGR image (same shape, uint8)
    """
    ...

def add_shadow(image_bgr):
    """
    Simulate a shadow falling across part of the road.
    Implementation: randomly select a vertical split point; darken one half 
    of the image by multiplying pixel values by 0.5.
    Returns: augmented BGR image (same shape, uint8)
    """
    ...

def add_fog(image_bgr, intensity=0.4):
    """
    Simulate foggy conditions.
    Implementation: blend image with a white image using alpha compositing.
    result = image * (1 - intensity) + 255 * intensity
    Returns: augmented BGR image (same shape, uint8)
    """
    ...

def random_horizontal_flip(image_bgr):
    """Flip image left-right with 50% probability."""
    ...

def apply_driving_augmentation(image_bgr, augmentations=('rain', 'brightness', 'shadow', 'fog', 'flip')):
    """
    Apply a random subset of driving augmentations to one image.
    Each augmentation is applied independently with 50% probability.
    Returns: augmented BGR image (same shape, uint8)
    """
    ...
```

**Then write a test runner that:**
1. Loads one synthetic driving image (create it with NumPy, use the makers from Lecture 5)
2. Applies each augmentation individually and displays a 2×3 grid: original + 5 augmented versions
3. Applies `apply_driving_augmentation()` 6 times to the same image to show stochastic variation
4. Saves both figures to `outputs/augmentation_grid.png` and `outputs/augmentation_stochastic.png`

**Required output:** 2 saved PNG files + print mean pixel value before/after each augmentation (to verify they're different).

**Metric to report in DONE.md:** The 2 PNG filenames + mean pixel value change for each augmentation type.

---

## Assignment 4 — Research: Measure the Real Impact of Your Augmentations on backbone_v1

**Type:** Research + design  
**Prior concepts:** Lecture 5 (backbone_v1 training, val_accuracy baseline), Lecture 6 (augmentation theory, callbacks)

### Task

**Part A: Establish baseline**
Load your best `backbone_v1.h5` from Lecture 5 Assignment 3. Record its `val_accuracy` and the confusion matrix on the 4-class synthetic driving dataset.

**Part B: Retrain with full augmentation stack**
Retrain backbone_v1 from scratch with:
- `modules/augmentation.py` from Assignment 3 applied as a preprocessing step (wrap it in a custom `tf.data` pipeline or just pre-augment your training batch)
- All 4 callbacks from Assignment 1
- Same 20 epochs

**Part C: Comparison**
```
                      | No Aug (L5 A3) | With Aug (L6 A4) | Delta
----------------------|----------------|-----------------|------
Val Accuracy          | 0.XX           | 0.XX            | +/-X
Epochs to best val    | XX             | XX              | XX
Best checkpoint epoch | XX             | XX              | XX
```

**Part D: Written analysis (in comments)**
1. Did augmentation improve val_accuracy? By how much?
2. Did augmentation reduce overfitting (compare train_acc - val_acc gap)?
3. Which of the 4 augmentations (`add_rain`, `add_brightness_jitter`, `add_shadow`, `add_fog`) would be most important for a real dashcam model trained on daytime data only? Justify.
4. In the real self-driving pipeline, at what point in the pipeline should augmentation happen — during training only, or also during inference? Why?

**Metric to report in DONE.md:** The full comparison table (Part C) + one-sentence answer to Part D question 4.
