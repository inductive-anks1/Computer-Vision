# Lecture 9 — Assignments: Deep Residual Learning and ResNets

> Gate rule: all 4 assignments submitted before Lecture 10 opens.
> Every assignment uses a different self-driving car use case.
> Each assignment mixes at least 2 prior lecture concepts.

---

## Assignment 1 — Reproduce: Implement Both Block Types from Scratch

**Type:** Reproduce from scratch  
**Prior concepts:** Lecture 4 (parameter counting), Lecture 8 (BatchNorm after conv, use_bias=False)  
**Self-driving use case:** Traffic sign digit recognition (extending Lecture 7's LeNet task)

### Task

Implement both residual block types from scratch — no Keras Applications, pure Keras functional API. Verify the skip connection math with synthetic driving data.

**Part A: Basic Block (ResNet-18 style)**
```
Input x → Conv(3×3, BN, ReLU) → Conv(3×3, BN) → [+shortcut] → ReLU → output
Shortcut: identity if same shape, else Conv(1×1, stride=stride, BN)
```

**Part B: Bottleneck Block (ResNet-50 style)**
```
Input x → Conv(1×1, BN, ReLU) → Conv(3×3, BN, ReLU) → Conv(1×1×4, BN) → [+shortcut] → ReLU
Shortcut: identity if same shape, else Conv(1×1, stride=stride, BN)
```

**Part C: Verify the skip connection math**

For each block type, print:
```
Basic Block:    input_shape, conv_path_shape, skip_shape, output_shape
Bottleneck:     input_shape, conv_path_shape, skip_shape, output_shape
```

Verify with these shapes:
1. Identity case: input (14, 14, 256), stride=1 → output should be (14, 14, 256)
2. Projection case: input (28, 28, 128), stride=2, filters=128 → output should be (14, 14, 512)

**Part D: Build a mini ResNet-18-style network for sign digit recognition**
- Use basic blocks
- Input: (32, 32, 1) grayscale sign patch
- 4 classes: 30/50/60/80 km/h
- Train for 20 epochs, report val_accuracy

**Compare with LeNet-5 (Lecture 7 Assignment 1):**
```
Model    | Params  | Val Acc | Residual?
---------|---------|---------|----------
LeNet-5  | ~61K    | 0.XX    | No
Mini-ResNet | ???  | 0.XX    | Yes
```

**Metric to report in DONE.md:** Shape verification table, val_accuracy, comparison with LeNet-5

---

## Assignment 2 — Experiment: Reproduce the Degradation Proof

**Type:** Reproduce experiment from paper  
**Prior concepts:** Lecture 5-6 (training pipeline, augmentation, callbacks), Lecture 8 (VGG depth discussion)  
**Self-driving use case:** Adverse condition classification (rain/fog/night/clear)

### Task

Reproduce Figure 1 from the ResNet paper. Build plain networks of different depths and show the degradation problem. Then show that residual connections fix it.

**Step 1: Define synthetic adverse condition dataset**
- Class 0 (`clear`): bright uniform images, mean pixel ~160
- Class 1 (`rain`): dark with vertical streaks (use `add_rain` from Lecture 6's `augmentation.py`)
- Class 2 (`fog`): bright but uniform high-value images (low contrast)
- Class 3 (`night`): very dark, small bright spots

**Step 2: Build architectures**

| Architecture | Depth | Type | Residual? |
|-------------|-------|------|-----------|
| Plain-8     | 8 layers | Stack of Conv+BN+ReLU | No |
| Plain-20    | 20 layers | Stack of Conv+BN+ReLU | No |
| ResNet-8    | 8 layers | Basic blocks | Yes |
| ResNet-20   | 20 layers | Basic blocks | Yes |

**Step 3: Train all 4 for 20 epochs with same callbacks (Lecture 6)**

**Required output (reproduce Figure 1 style):**
```
Architecture | Train Acc | Val Acc | Gap | Degraded vs shallower?
-------------|-----------|---------|-----|----------------------
Plain-8      | 0.XX      | 0.XX    | 0.XX| Baseline
Plain-20     | 0.XX      | 0.XX    | 0.XX| Plain-20 WORSE than Plain-8?
ResNet-8     | 0.XX      | 0.XX    | 0.XX| Baseline
ResNet-20    | 0.XX      | 0.XX    | 0.XX| ResNet-20 better than ResNet-8?
```

The table should show: Plain-20 has worse training accuracy than Plain-8 (degradation). ResNet-20 has equal or better accuracy than ResNet-8 (no degradation).

**Answer in comments:**
1. Did you observe degradation in plain networks? (yes/no, by how much?)
2. Did ResNets fix the degradation? (compare ResNet-8 vs ResNet-20)
3. This was the core claim of the paper — does your experiment support it?

**Metric to report in DONE.md:** Full table, answer to all 3 questions.

---

## Assignment 3 — Pipeline: Build `modules/backbone_v3.py`

**Type:** Integrate into the self-driving pipeline  
**Prior concepts:** Lectures 5+8 (backbone interfaces), Lecture 6 (augmentation)  
**Self-driving use cases:** THREE use cases in ONE module

### Task

Build `modules/backbone_v3.py` — a ResNet-50 transfer learning backbone that serves three different self-driving use cases through a single unified interface.

```python
# modules/backbone_v3.py

class ResNetDrivingBackbone:
    """
    ResNet-50 transfer learning backbone with three specialization modes.

    Modes:
      'scene'       → 4-class scene (day_highway, day_city, night, parking)
      'pedestrian'  → 2-class binary (pedestrian / not_pedestrian)
      'condition'   → 4-class weather (clear, rain, fog, night)
    """
    TASK_CONFIGS = {
        'scene':      {'classes': ['day_highway', 'day_city', 'night', 'parking'],  'n': 4},
        'pedestrian': {'classes': ['not_pedestrian', 'pedestrian'],                  'n': 2},
        'condition':  {'classes': ['clear', 'rain', 'fog', 'night'],                'n': 4},
    }

    def __init__(self, task='scene', fine_tune_from=140):
        """
        task: one of 'scene', 'pedestrian', 'condition'
        fine_tune_from: layer index to unfreeze during fine-tuning (0=all, 140=last ~15 layers)
        """
        ...

    def build_model(self) -> tf.keras.Model:
        """
        Load ResNet50 (imagenet, no top) → GAP → Dense(256,relu) → Dropout(0.5) → Dense(n, softmax)
        Freeze all base layers initially.
        """
        ...

    def enable_fine_tuning(self):
        """Unfreeze layers from fine_tune_from onwards. Recompile with lr=1e-5."""
        ...

    def train(self, X, y, epochs_head=10, epochs_ft=10, validation_split=0.2):
        """Two-stage training. Return (h1, h2)."""
        ...

    def predict(self, bgr_image) -> dict:
        """
        Input: BGR uint8 any size
        Output: {'class': str, 'confidence': float, 'task': str, 'all_probs': dict}
        """
        ...

    def save(self, path): ...
    def load(self, path): ...
```

**Test runner requirements:**
1. Build and train `backbone_v3(task='scene')` — verify it outperforms backbone_v2 (VGG) from Lecture 8
2. Build and train `backbone_v3(task='pedestrian')` — binary classifier for pedestrian patches
3. Build and train `backbone_v3(task='condition')` — weather/condition classifier
4. Print final comparison:
   ```
   Task           | Model         | Val Acc | Params (trainable)
   ---------------|---------------|---------|--------------------
   Scene          | backbone_v2   | 0.XX    | ~X.XM
   Scene          | backbone_v3   | 0.XX    | ~X.XM
   Pedestrian     | backbone_v3   | 0.XX    | ~X.XM
   Condition      | backbone_v3   | 0.XX    | ~X.XM
   ```
5. Save all 3 checkpoints: `checkpoints/backbone_v3_scene.h5`, `...pedestrian.h5`, `...condition.h5`

**Metric to report in DONE.md:** All 3 val_accuracies, backbone_v2 vs backbone_v3 comparison for scene task.

---

## Assignment 4 — Research: Read the Paper + Projection Shortcut Math + Pipeline Integration

**Type:** Research and design  
**Prior concepts:** Lectures 3 (output size formula), 7 (architecture table), 8-9 (TL strategies)

### Part A: Read the ResNet Paper

Read: https://arxiv.org/abs/1512.03385

Mandatory sections:
- Section 1 (Introduction — 3 paragraphs on degradation)
- Section 3.1 (Residual Learning formulation)
- Section 3.2 (Identity vs Shortcut mapping)
- Table 1 (Architecture specs for 18/34/50/101/152)
- Figure 4 (plain-18 vs plain-34 vs ResNet-18 vs ResNet-34 on ImageNet)

### Part B: Implement and Verify the Projection Shortcut

Given input shape `(56, 56, 64)` and target output shape `(28, 28, 256)`:

1. Compute manually (no code): what 1×1 conv achieves this transformation?
   - Kernel size: ___
   - Stride: ___
   - Num filters: ___
   - Output formula: `floor((56 - 1 + 0) / ?) + 1 = 28` → what is the stride?

2. Implement and verify in code:
```python
def projection_shortcut_math():
    """
    Verify projection shortcut shapes.
    Returns dict with input_shape, conv_path_shape, shortcut_shape, output_shape.
    All shapes must match for Add() to work.
    """
    ...
```

Print:
```
Input tensor:       (batch, 56, 56, 64)
After conv path:    (batch, 28, 28, 256)
After shortcut:     (batch, 28, 28, 256)   ← must match
After Add():        (batch, 28, 28, 256)   ← verified
```

### Part C: Architecture Table (complete it)

Extend your architecture comparison table from Lecture 7 Assignment 4:

```
Architecture | Year | Params | Depth | Block Type     | Skip? | ImageNet top-5
-------------|------|--------|-------|----------------|-------|---------------
LeNet-5      | 1998 | ~60K   | 5     | —              | No    | N/A
AlexNet      | 2012 | ~60M   | 8     | —              | No    | 15.3%
VGGNet-16    | 2014 | ~138M  | 16    | Conv(3×3)×2-3  | No    | 7.3%
ResNet-34    | 2015 | ~21M   | 34    | Basic(3×3×2)   | Yes   | 7.73%
ResNet-50    | 2015 | ~25M   | 50    | Bottleneck(3)  | Yes   | 6.71%
ResNet-152   | 2015 | ~60M   | 152   | Bottleneck(3)  | Yes   | 5.71%
Your backbone_v3 | 2026 | ???| ResNet-50 | Bottleneck | Yes | N/A
```

### Part D: Written Analysis

1. From Figure 4 in the paper: plain-34 has HIGHER training error than plain-18. Explain why this is the degradation problem and NOT overfitting. (2 sentences)

2. The paper offers 3 shortcut options (A: zero-padding, B: projection for dimension-change only, C: all shortcuts are projection). Option B gave the best results. Why would option C (all projections) NOT be the best? (Hint: extra parameters from projections when identity would work)

3. For a real-time self-driving system (30fps), you need inference in <5ms per frame. ResNet-50 inference takes ~15ms. What modifications would you make to keep ResNet's residual connections while reducing inference time? (Hint: fewer stages, smaller filter counts, depthwise separable convolutions)

**Metric to report in DONE.md:** Projection shortcut verification output, complete architecture table, answer to question 3 (2 sentences).
