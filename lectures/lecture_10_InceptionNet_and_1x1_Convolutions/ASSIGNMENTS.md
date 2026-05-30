# Lecture 10 — Assignments: InceptionNet, 1×1 Convolutions, and Multi-Scale Features

> Gate rule: all 4 assignments submitted before Lecture 11 opens.
> Every assignment uses a DIFFERENT self-driving car use case where multi-scale features matter.
> Every assignment combines concepts from at least 2 prior lectures.

---

## Assignment 1 — Reproduce: Implement the Inception Module + Verify the 10× Compute Reduction

**Type:** Reproduce from scratch  
**Prior concepts:** Lecture 4 (parameter counting), Lecture 8 (3×3 kernel argument), Lecture 9 (functional API)  
**Self-driving use case:** Multi-scale traffic sign classification — same sign type at different distances

### Task

Build the Inception module from scratch using Keras functional API. Verify the 10× compute reduction (from the slides) with explicit math.

**Part A: Naive Inception (no 1×1 reduction)**

```python
def naive_inception(x, f_1x1, f_3x3, f_5x5):
    """
    Branches:
      - 1×1 conv with f_1x1 filters
      - 3×3 conv with f_3x3 filters (directly on input)
      - 5×5 conv with f_5x5 filters (directly on input)
      - 3×3 maxpool (preserves all input channels)
    Concatenate all 4.
    """
    ...
```

**Part B: Real Inception (with 1×1 reduction)**

```python
def inception_module(x, f_1x1, f_3x3_reduce, f_3x3, f_5x5_reduce, f_5x5, f_pool_proj):
    """
    Branches:
      - 1×1 conv
      - 1×1 reduce → 3×3 conv
      - 1×1 reduce → 5×5 conv
      - 3×3 maxpool → 1×1 project
    Concatenate all 4.
    """
    ...
```

**Part C: Compute the 10× reduction**

For input `(28, 28, 192)`, compute (using the formula `output_pixels × kernel_size × input_channels`):

```
NAIVE 5×5 branch (32 filters, no reduction):
  Compute = 28 × 28 × 32 × (5 × 5 × 192) = ???

REAL 5×5 branch (16 reduce, then 32 filters):
  Compute_step1 = 28 × 28 × 16 × (1 × 1 × 192) = ???
  Compute_step2 = 28 × 28 × 32 × (5 × 5 × 16)  = ???
  Total = ???

Reduction factor = naive / real = ???   (target: ~10×)
```

**Part D: Build and verify shapes**

Test on input `(28, 28, 192)`:
- Naive Inception output shape (with f_1x1=64, f_3x3=128, f_5x5=32): ???
- Real Inception output (3a config: 64, 96, 128, 16, 32, 32): should be `(28, 28, 256)`

**Required output:**
1. Print compute table:
   ```
   Branch       | Naive compute | Real compute | Reduction
   3×3 branch   | XX,XXX,XXX    | XX,XXX,XXX   | X.XX×
   5×5 branch   | XX,XXX,XXX    | XX,XXX,XXX   | X.XX× (target: ~10×)
   ```
2. Print shape verification: input shape → output shape for both modules.
3. Parameter counts: naive module params vs real module params.

**Self-driving connection:** Sign at 50m (10×10 px) needs 3×3 conv; at 5m (200×200 px) needs 5×5 conv. Inception handles both.

**Metric to report in DONE.md:** The full compute table; the reduction factor for 5×5 branch.

---

## Assignment 2 — Modify & Experiment: ResNet vs Inception on Adverse Scenes

**Type:** Modify and measure  
**Prior concepts:** Lecture 6 (callbacks, augmentation), Lecture 9 (ResNet), Lecture 10 (Inception)  
**Self-driving use case:** Lane departure detection — fine lane lines AND broader road context simultaneously

### Task

Build a mini ResNet and a mini Inception network for binary lane-departure detection. Compare them on:
- Parameter count
- Training time
- Validation accuracy
- Robustness to multi-scale features (test on small vs large synthetic lanes)

**Step 1: Build the architectures**

```python
def build_mini_resnet(input_shape=(64, 64, 3), n_classes=2):
    """4 residual blocks. Use the basic block from Lecture 9 Assignment 1."""
    ...

def build_mini_inception(input_shape=(64, 64, 3), n_classes=2):
    """3 Inception modules + initial stem. No auxiliary classifiers."""
    # stem: Conv(32, 5×5, stride=2, same) → MaxPool
    # inception × 3 (smaller filter counts for 64×64 input)
    # GAP → Dense(2)
    ...
```

**Step 2: Synthetic lane departure dataset**

Generate `(64, 64, 3)` images:
- Class 0 (`within_lane`): horizontal road, lane line in the CENTER of the frame
- Class 1 (`departing`): lane line shifted to one side (offset by 10-25 pixels)

Use Lecture 6's augmentation for diversity. 200 images per class.

**Step 3: Test with multi-scale features**

Create THREE evaluation sets, each with a different lane line WIDTH:
- Thin lanes (1-2 pixels wide) — needs fine kernels
- Medium lanes (4-5 pixels wide) — moderate
- Thick lanes (8-10 pixels wide) — needs larger kernels

Evaluate both models on all 3 test sets.

**Required output table:**
```
Model        | Params  | Train Time | Val Acc  | Thin Acc | Med Acc | Thick Acc
-------------|---------|------------|----------|----------|---------|----------
Mini-ResNet  | XX,XXX  | Xs         | 0.XX     | 0.XX     | 0.XX    | 0.XX
Mini-Incept  | XX,XXX  | Xs         | 0.XX     | 0.XX     | 0.XX    | 0.XX
```

**Answer in comments:**
1. Which model is more parameter-efficient?
2. Does Inception's multi-scale design show advantages on the varied-width test sets?
3. Is the difference large enough to justify the extra implementation complexity?

**Metric to report in DONE.md:** Full table; one-sentence verdict on which architecture wins for THIS task.

---

## Assignment 3 — Pipeline: Build `modules/backbone_v4.py`

**Type:** Integrate into the self-driving pipeline  
**Prior concepts:** Lectures 5/8/9 (backbone interfaces), Lecture 6 (augmentation), Lecture 10 (Inception)  
**Self-driving use case:** Multi-task feature extraction — one backbone serving lane / object / scene heads

### Task

Build `modules/backbone_v4.py` — an InceptionV3-based transfer learning backbone. Its **distinguishing feature**: it exposes intermediate feature maps from multiple Inception blocks (multi-scale feature pyramid), which is essential for downstream tasks that need multi-resolution features (object detection, segmentation).

```python
# modules/backbone_v4.py

class InceptionDrivingBackbone:
    """
    InceptionV3 transfer learning with multi-scale feature exposure.
    Use case: One backbone, multiple downstream task heads.
    """
    CLASSES = ['day_highway', 'day_city', 'night', 'parking']
    INPUT_SHAPE = (224, 224, 3)
    
    # Feature pyramid layers to expose (intermediate Inception block outputs)
    PYRAMID_LAYERS = ['mixed3', 'mixed5', 'mixed7', 'mixed10']
    
    def __init__(self, fine_tune_from=249):
        self.fine_tune_from = fine_tune_from
        self.model = None
        self.base_model = None
        self.feature_extractor = None  # multi-output model
    
    def build_model(self):
        """Load InceptionV3, freeze base, add classification head."""
        # from tensorflow.keras.applications import InceptionV3
        # base = InceptionV3(weights='imagenet', include_top=False, ...)
        # base.trainable = False
        # ... GAP → Dense(256) → Dropout(0.5) → Dense(n_classes, softmax)
        ...
    
    def build_feature_extractor(self):
        """
        Build a multi-output model that returns features from each PYRAMID_LAYER.
        This is the unique capability of backbone_v4 — multi-scale features
        for downstream tasks (detection, segmentation).
        """
        # outputs = [base.get_layer(name).output for name in PYRAMID_LAYERS]
        # self.feature_extractor = Model(base.input, outputs)
        ...
    
    def extract_pyramid_features(self, bgr_image):
        """
        Input:  BGR uint8 image
        Output: dict of {layer_name: feature_map (H, W, C)} for each pyramid layer
        """
        ...
    
    def enable_fine_tuning(self):
        """Unfreeze layers from fine_tune_from onwards, recompile with lr=1e-5."""
        ...
    
    def train(self, X, y, epochs_head=10, epochs_ft=10, validation_split=0.2):
        """Two-stage training."""
        ...
    
    def predict(self, bgr_image):
        """Single image inference → dict with class, confidence, all_probs."""
        ...
    
    def save(self, path): ...
    def load(self, path): ...
```

**Test runner must:**

1. Build the model and print layer summary (verify ~22M total params, ~262K trainable in head)
2. Train (2-stage) on the 4-class driving scene dataset; print final val_accuracy
3. Call `build_feature_extractor()` and `extract_pyramid_features()` on one test image
4. Print pyramid feature shapes — should be progressively smaller and deeper:
   ```
   mixed3:  shape (H1, W1, C1) — early features (fine)
   mixed5:  shape (H2, W2, C2)
   mixed7:  shape (H3, W3, C3)
   mixed10: shape (H4, W4, C4) — deep features (coarse, semantic)
   ```
5. Visualize one feature map per pyramid level — save as `outputs/v4_pyramid_features.png`
6. Save the model: `checkpoints/backbone_v4.h5`

**Then compare** with backbone_v3 (ResNet) on the same task:
```
Backbone    | Total Params | Trainable | Val Acc  | Multi-scale features?
v3 (ResNet) | ~25M         | XX         | 0.XX     | No (just final FC)
v4 (Incep)  | ~22M         | XX         | 0.XX     | Yes (pyramid)
```

**Metric to report in DONE.md:** Val_accuracy, pyramid feature shapes, the comparison table.

---

## Assignment 4 — Research: Auxiliary Classifiers + Inception V1 vs V2/V3

**Type:** Research and design  
**Prior concepts:** Lectures 8-9 (transfer learning), Lecture 10 (Inception)  
**Self-driving use case:** Driver-attention classifier (small dataset, deep model, vanishing gradient risk)

### Part A: Read the InceptionNet paper

Read: https://arxiv.org/abs/1409.4842

Mandatory sections:
- Section 1 (Introduction): the motivation paragraphs
- Section 4 (Architectural Details — Figure 2): naive vs final Inception module
- Section 5 (GoogLeNet — Table 1): all filter counts
- Section 7 (Training Methodology): how auxiliary classifiers are used

### Part B: Implement and verify the auxiliary classifier

Build the auxiliary classifier from the class notebook:

```python
def auxiliary_classifier(x, num_classes):
    aux = layers.AveragePooling2D((5, 5), strides=(3, 3))(x)
    aux = layers.Conv2D(128, (1, 1), padding='same', activation='relu')(aux)
    aux = layers.Flatten()(aux)
    aux = layers.Dense(1024, activation='relu')(aux)
    aux = layers.Dropout(0.7)(aux)
    aux = layers.Dense(num_classes, activation='softmax')(aux)
    return aux
```

Build a tiny CNN with TWO auxiliary classifiers attached at different depths. Train it with the weighted loss:

```python
total_loss = 1.0 × main_loss + 0.3 × aux1_loss + 0.3 × aux2_loss
```

Compare against an identical CNN without auxiliary classifiers. Train both on a small (200 image) synthetic driving dataset for 30 epochs. Report:
```
Setup                    | Final val_acc | Best epoch | Train→val gap
-------------------------|---------------|------------|---------------
Without auxiliaries      | 0.XX          | XX         | 0.XX
With auxiliaries (0.3w)  | 0.XX          | XX         | 0.XX
```

### Part C: Inception V1 vs V3 — Factorized Convolutions

From the V3 paper (Szegedy 2015), one improvement is **factorizing 5×5 into two 3×3 convs**.

1. Compute the parameter savings for replacing one 5×5 conv (32 filters, input 192 channels) with two 3×3 convs (32 filters each):
   ```
   1×(5×5×192×32) = ???
   2×(3×3×192×32) = ???   (if both layers have 32 channels)
   Savings: ???%
   ```

2. From the slides (the diagram of `(1×1 → 3×3) ⊕ (1×1 → 5×5)`):
   Why is it correct that two stacked 3×3 convs have the same receptive field as one 5×5? Write the receptive-field math.

### Part D: Written Analysis

1. The class notebook trained GoogLeNet with THREE outputs (main + 2 aux). At inference, only the main output is used. Why are the auxiliaries kept during training if they're discarded at inference?

2. From Lecture 9, ResNet uses skip connections to solve vanishing gradients. From Lecture 10, Inception uses auxiliary classifiers. Which solution is better, and why has the modern community converged on skip connections?

3. For a self-driving car system with FOUR downstream tasks (lane detection, object detection, scene classification, weather detection), would you prefer:
   - (a) Four separate ResNet-50 backbones (one per task), or
   - (b) One InceptionV3 backbone with feature pyramid + four task heads?
   
   Justify your answer in terms of inference latency, memory, and accuracy tradeoffs.

**Metric to report in DONE.md:** The auxiliary classifier comparison table; the V1 vs V3 parameter savings calculation; one-sentence answer to question 3.
