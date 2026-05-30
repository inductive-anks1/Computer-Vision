# Lecture 8 — Assignments: VGG16, VGG19, and Transfer Learning

> Gate rule: all 4 assignments submitted before Lecture 9 opens.
> Self-driving car domain throughout.
> Intentional concept mixing from Lectures 3–7.

---

## Assignment 1 — Reproduce: VGG16 from Scratch + Parameter Audit

**Type:** Reproduce from scratch  
**Prior concepts:** Lecture 4 (parameter counting), Lecture 7 (architecture comparison table)

### Task

Implement VGG16 from scratch in Keras. Verify the total parameter count matches the published 138.4M. Train on the 4-class driving scene dataset from Lecture 5.

**Architecture to implement exactly:**
```
Block 1: Conv2D(64)×2  + MaxPool   Input: (224,224,3)
Block 2: Conv2D(128)×2 + MaxPool
Block 3: Conv2D(256)×3 + MaxPool
Block 4: Conv2D(512)×3 + MaxPool
Block 5: Conv2D(512)×3 + MaxPool   Output: (7,7,512)
Flatten → Dense(4096, relu, Dropout 0.5) → Dense(4096, relu, Dropout 0.5) → Dense(4, softmax)
```

Note: Use 224×224 input (VGG standard). This means resizing your 64×64 synthetic images up.

**Part A: Parameter audit table**

Manually compute every block's parameters and verify against `model.summary()`:
```
Block | Layers          | Formula               | Params
------|-----------------|----------------------|--------
B1    | 2×Conv(64)      | 64×(9×3+1) + 64×(9×64+1)    | ???
B2    | 2×Conv(128)     | 128×(9×64+1) + 128×(9×128+1) | ???
B3    | 3×Conv(256)     | 256×(9×128+1) + 2×[256×(9×256+1)] | ???
B4    | 3×Conv(512)     | ... | ???
B5    | 3×Conv(512)     | ... | ???
FC6   | Dense(4096)     | (25088+1)×4096 | ???
FC7   | Dense(4096)     | (4096+1)×4096  | ???
FC8   | Dense(4)        | (4096+1)×4     | ???
TOTAL |                 |                | ~138.4M
```

**Part B: Compare vs backbone_v1 (Lecture 5)**
```
Model          | Params    | Val Acc (20ep) | Params/M | Acc/Param efficiency
---------------|-----------|----------------|----------|---------------------
backbone_v1    | ~X,XXX    | 0.XX           | X.XXX    | 0.XX
VGG16-scratch  | ~138.4M   | 0.XX           | 138.4    | 0.XX
```

**Why VGG16 from scratch will give bad results on 400 training images:** This is intentional. The "very bad results" section from the class notebook is the lesson. Report what you get.

**Metric to report in DONE.md:** Full parameter table, val_accuracy (expect it to be poor), efficiency comparison with backbone_v1.

---

## Assignment 2 — Modify & Experiment: Three Transfer Learning Strategies

**Type:** Modify and measure  
**Prior concepts:** Lecture 6 (callbacks, augmentation), Lecture 7 (AlexNet dropout, fine-tuning concept)

### Task

Run 3 transfer learning experiments on the 4-class driving scene dataset. Compare training time, final val_accuracy, and the overfitting gap.

**Experiment A: VGG16 From Scratch (baseline from Assignment 1)**
- No pre-trained weights, train all 138M params
- Expected: poor val_accuracy, high overfitting

**Experiment B: Feature Extraction (frozen conv base)**
```python
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False  # freeze ALL
# Add: Flatten → Dense(512, relu) → Dropout(0.5) → Dense(4, softmax)
# Compile: Adam(lr=0.0001)
```

**Experiment C: Fine-tuning (unfreeze Block 5 only)**
```python
# Stage 1: Same as Experiment B (10 epochs, head only)
# Stage 2: Unfreeze block5 layers (indices 15+)
#           Recompile with Adam(lr=1e-5)
#           Train for 10 more epochs
```

**Required output table:**
```
Experiment              | Params Train | Train Time | Val Acc | Best Epoch | Gap
------------------------|-------------|------------|---------|------------|-----
A: From Scratch         | 138.4M      | Xs         | 0.XX    | XX         | 0.XX
B: Feature Extraction   | ~X.XM       | Xs         | 0.XX    | XX         | 0.XX
C: Fine-tuning (Blk5)   | ~X.XM       | Xs         | 0.XX    | XX         | 0.XX
```

Note: "Params Train" = parameters that are actually updated (trainable params only).

**Answer in comments:**
1. How much faster is B than A? What does this tell you about the value of frozen layers?
2. Does fine-tuning (C) improve over feature extraction (B)? By how much?
3. For a production dashcam system with only 500 labeled images, which strategy would you use?

**Metric to report in DONE.md:** The full comparison table; answer to question 3 (1 sentence).

---

## Assignment 3 — Pipeline: Build `modules/backbone_v2.py`

**Type:** Integrate into the self-driving pipeline  
**Prior concepts:** Lectures 5+6 (backbone_v1 interface, augmentation), Lecture 7 (lenet_classifier interface)

### Task

Create `modules/backbone_v2.py` — the VGG16-based backbone for the self-driving pipeline. This replaces `backbone_v1.py` for tasks requiring higher accuracy.

```python
# modules/backbone_v2.py

class VGGDrivingClassifier:
    """
    VGG16 transfer learning backbone for driving scene classification.
    Replaces backbone_v1 when accuracy matters more than speed.
    """
    CLASSES = ['day_highway', 'day_city', 'night', 'parking']
    INPUT_SHAPE = (224, 224, 3)

    def __init__(self, fine_tune_from_block=5):
        """
        fine_tune_from_block: int, 1-5 or None
          None  → feature extraction only (all conv frozen)
          5     → fine-tune Block 5 only (layers 15+)
          4     → fine-tune Blocks 4+5 (layers 11+)
        """
        self.fine_tune_from_block = fine_tune_from_block
        self.model = None
        self.base_model = None

    def build_model(self):
        """
        Build VGG16 transfer learning model.
        Stage 1: frozen base + custom head
        """
        from tensorflow.keras.applications import VGG16
        from tensorflow.keras import layers, models
        import tensorflow as tf

        self.base_model = VGG16(weights='imagenet', include_top=False,
                                input_shape=self.INPUT_SHAPE)
        self.base_model.trainable = False

        self.model = models.Sequential([
            self.base_model,
            layers.GlobalAveragePooling2D(),  # use GAP, not Flatten (better generalization)
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(len(self.CLASSES), activation='softmax'),
        ])
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return self.model

    def enable_fine_tuning(self):
        """
        Enable fine-tuning from fine_tune_from_block.
        Call after initial head training. Always recompile after calling.
        """
        import tensorflow as tf
        BLOCK_LAYER_STARTS = {1: 0, 2: 4, 3: 7, 4: 11, 5: 15}
        if self.fine_tune_from_block is None:
            return
        freeze_until = BLOCK_LAYER_STARTS.get(self.fine_tune_from_block, 15)
        self.base_model.trainable = True
        for layer in self.base_model.layers[:freeze_until]:
            layer.trainable = False
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def train(self, X_train, y_train, epochs_head=10, epochs_finetune=10,
              validation_split=0.2):
        """
        Two-stage training:
          Stage 1: train head only (head epochs)
          Stage 2: fine-tune (fine-tune epochs, if fine_tune_from_block set)
        Returns (history_stage1, history_stage2) or (history_stage1, None)
        """
        ...

    def predict(self, bgr_image):
        """
        Input: BGR image any size
        Output: {'class': 'day_highway', 'confidence': 0.92, 'all_probs': {...}}
        Steps: resize to 224×224, BGR→RGB, /255, expand_dims, predict, argmax
        """
        ...

    def save(self, path): ...
    def load(self, path): ...
```

**Test runner requirements:**
1. Build model and print `model.summary()` — verify trainable vs non-trainable params
2. Train Stage 1 (10 epochs, head only), print val_accuracy after stage 1
3. Call `enable_fine_tuning()`, train Stage 2 (10 epochs), print val_accuracy after stage 2
4. Run `predict()` on 4 synthetic scene images
5. Save to `checkpoints/backbone_v2.h5`
6. Print comparison: `backbone_v1 val_acc` vs `backbone_v2 val_acc`

**Metric to report in DONE.md:** Stage 1 and Stage 2 val_accuracy; backbone_v1 vs backbone_v2 comparison; inference result for all 4 classes.

---

## Assignment 4 — Research: Fine-Tuning Depth Ablation + VGGNet Paper

**Type:** Research and design  
**Prior concepts:** Lectures 3 (receptive field), 7 (architecture table), 8 (TL strategies)

### Part A: Read VGGNet Paper
Read: https://arxiv.org/abs/1409.1556

Focus: Section 2 (Table 1 — all 6 VGG configurations), Section 2.1 (why 3×3 kernels), Section 4.1 (single-test-scale performance table).

### Part B: Fine-Tuning Depth Ablation

Train the same VGG16 TL model with 4 different freeze depths and measure val_accuracy:

| Config | Frozen blocks | Trainable layers | Trainable params |
|--------|--------------|-----------------|-----------------|
| FE     | 1-5 (all)    | head only        | ~X              |
| FT-B5  | 1-4          | block 5 + head   | ~X              |
| FT-B45 | 1-3          | blocks 4-5 + head | ~X             |
| FT-ALL | none         | all layers       | ~138.4M         |

Print results table:
```
Config  | Trainable Params | Val Acc | Train Time | Overfit Gap
--------|-----------------|---------|------------|------------
FE      | X               | 0.XX    | Xs         | 0.XX
FT-B5   | X               | 0.XX    | Xs         | 0.XX
FT-B45  | X               | 0.XX    | Xs         | 0.XX
FT-ALL  | 138.4M          | 0.XX    | Xs         | 0.XX
```

### Part C: Written Analysis

1. From the VGGNet paper (Section 2.1), write the exact parameter comparison showing why two 3×3 convolutions are better than one 5×5. Show the math.

2. Looking at your ablation table: does unfreezing more layers always improve val_accuracy? If not, why?

3. From Yosinski et al. (2014) — features from which VGG block are most transferable to a self-driving scene? Justify using the concept of "general vs task-specific features."

4. For a self-driving car deployed in a country where road markings are yellow (not white), would you need to fine-tune VGG16's Block 1 (edge detectors) or Block 5 (semantic features)? Justify.

**Metric to report in DONE.md:** Full ablation table; parameter math (3×3 vs 5×5); answer to question 4 (2 sentences).
