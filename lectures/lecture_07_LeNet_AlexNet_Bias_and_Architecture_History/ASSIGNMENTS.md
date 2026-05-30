# Lecture 7 — Assignments: LeNet, AlexNet, Bias, and Architecture History

> Gate rule: all 4 assignments submitted before Lecture 8 opens.
> Every assignment must produce a measurable numeric output.
> Architecture depth required — do not just use `model.summary()`, manually verify every parameter count.

---

## Assignment 1 — Reproduce: Implement LeNet-5 Exactly

**Type:** Reproduce from scratch  
**Prior concepts:** Lecture 4 (parameter counting), Lecture 5 (training pipeline), Lecture 3 (AvgPool)

### Task

Implement LeNet-5 **exactly** as described in the 1998 paper. Train it on a synthetic task relevant to self-driving: **road sign digit recognition** — classify the speed limit digit from a sign (classes: 3, 5, 6, 8 → representing "30", "50", "60", "80" km/h).

**Architecture to implement (exact):**
```
Input: (32, 32, 1)  ← grayscale
C1:  Conv2D(6, 5×5, tanh, padding='valid')   → (28, 28, 6)
S2:  AveragePooling2D(2×2, strides=2)         → (14, 14, 6)
C3:  Conv2D(16, 5×5, tanh, padding='valid')  → (10, 10, 16)
S4:  AveragePooling2D(2×2, strides=2)         → (5, 5, 16)
C5:  Conv2D(120, 5×5, tanh, padding='valid') → (1, 1, 120)
Flatten                                        → 120
F6:  Dense(84, tanh)
Out: Dense(4, softmax)   ← 4 digit classes for our task
```

**Synthetic data:** Generate 200 images per class using NumPy:
- Class 0 ("3"): 32×32 grayscale image with a curved vertical stroke on the right
- Class 1 ("5"): horizontal top bar + vertical left stroke
- Class 2 ("6"): circular stroke
- Class 3 ("8"): two stacked circles
- Simplification: use distinct Gaussian noise patterns per class — the shape is synthetic but class-discriminative

**Required output:**
1. `model.summary()` — print it
2. Manually verify parameter count for each layer using the formula. Print a table:
   ```
   Layer | Formula          | Expected | model.summary()
   C1    | 6×(5×5×1+1)     | 156      | 156
   C3    | 16×(5×5×6+1)    | 2416     | 2416
   ...
   ```
3. Train for 30 epochs, print final `val_accuracy`
4. Run inference on 4 test images (one per class), print predicted digit

**Metric to report in DONE.md:** `val_accuracy = X.XX`, full parameter table, 4 inference results

---

## Assignment 2 — Modify & Experiment: Scaled AlexNet vs LeNet on Driving Scene Classification

**Type:** Modify and measure  
**Prior concepts:** Lecture 5 (4-class backbone, training pipeline), Lecture 6 (callbacks, augmentation), Lecture 4 (parameter counting)

### Task

Implement a **scaled-down AlexNet** (adapted for 64×64 input) and compare it against LeNet-5 on the 4-class driving scene dataset.

**Scaled AlexNet for 64×64 input:**
```
Input: (64, 64, 3) — RGB driving scenes

Conv1: Conv2D(32, 5×5, stride=2, relu, padding='valid') + MaxPool(3×3, s=2)
Conv2: Conv2D(64, 3×3, relu, padding='same')           + MaxPool(3×3, s=2)
Conv3: Conv2D(128, 3×3, relu, padding='same')
Conv4: Conv2D(128, 3×3, relu, padding='same')
Conv5: Conv2D(64, 3×3, relu, padding='same')           + MaxPool(2×2, s=2)
Flatten
FC6:   Dense(512, relu) + Dropout(0.5)
FC7:   Dense(256, relu) + Dropout(0.5)
Out:   Dense(4, softmax)
```

**LeNet adapted for 64×64 RGB driving classification:**
```
Input: (64, 64, 3)
Conv2D(6, 5×5, tanh) → AveragePooling2D(2×2) →
Conv2D(16, 5×5, tanh) → AveragePooling2D(2×2) →
Flatten → Dense(120, tanh) → Dense(84, tanh) → Dense(4, softmax)
```

**Required comparison table:**
```
Architecture    | Params  | Train Time | Val Acc | Best Val Acc | Overfit Gap
----------------|---------|------------|---------|--------------|------------
LeNet (adapted) | X,XXX   | Xs         | 0.XX    | 0.XX         | 0.XX
Scaled AlexNet  | XXX,XXX | Xs         | 0.XX    | 0.XX         | 0.XX
backbone_v1(L5) | XXX,XXX | Xs         | 0.XX    | 0.XX         | 0.XX
```

Train all 3 architectures with the same callbacks (from Lecture 6), same augmentation, same dataset.

**Answer in comments:**
1. Does AlexNet's Dropout visibly reduce the overfit gap compared to LeNet?
2. Which architecture gives the best val_accuracy per parameter?
3. For an embedded self-driving system (Raspberry Pi, 1ms inference budget), which would you choose?

**Metric to report in DONE.md:** Full comparison table; efficiency metric (val_acc / params in millions)

---

## Assignment 3 — Pipeline: Build `modules/lenet_classifier.py`

**Type:** Integrate into the self-driving pipeline  
**Prior concepts:** Lectures 2–4 (pixel manipulation, RGB, convolution), Lecture 5 (backbone_v1 interface pattern), Lecture 6 (augmentation)

### Task

Add a second backbone option to your self-driving pipeline: a LeNet-based **fast lightweight classifier** for simple tasks that don't need full 4-class backbone power.

**Use case:** Traffic sign digit recognition — when the object detector (Lecture 17) detects a speed limit sign, `lenet_classifier.py` reads the digit from the cropped 32×32 sign patch.

```python
# modules/lenet_classifier.py

class SignDigitClassifier:
    """
    Lightweight LeNet-5-based classifier for traffic sign digit recognition.
    Input: 32×32 grayscale cropped sign patch
    Output: predicted speed limit (30, 50, 60, 80)
    """
    CLASSES = [30, 50, 60, 80]  # km/h speed limits
    INPUT_SHAPE = (32, 32, 1)

    def build_model(self) -> tf.keras.Model:
        """Exact LeNet-5 architecture, 4 output classes."""
        ...

    def preprocess(self, bgr_image: np.ndarray) -> np.ndarray:
        """
        Convert BGR dashcam crop → 32×32×1 float32 for inference.
        Steps: BGR→Grayscale, resize to 32×32, normalize /255, expand_dims
        """
        ...

    def train(self, X_train, y_train, epochs=30, validation_split=0.2):
        """Train and return history."""
        ...

    def predict(self, bgr_patch: np.ndarray) -> dict:
        """
        Input: BGR crop of a speed limit sign (any size)
        Output: {'speed_limit': 60, 'confidence': 0.91, 'all_probs': {...}}
        """
        ...

    def save(self, path): ...
    def load(self, path): ...
```

**Synthetic test:**
1. Generate 4 synthetic 32×32 grayscale patches (one per speed limit)
2. Apply Lecture 6 augmentation (brightness jitter, slight rotation) to training data
3. Train for 30 epochs with ModelCheckpoint + EarlyStopping
4. Test `predict()` on 4 unseen patches
5. Save to `checkpoints/lenet_sign_classifier.h5`

**Required output:**
- `model.summary()` — verify ~61K parameters
- `val_accuracy` after training
- Inference on 4 test patches: print `{'speed_limit': X, 'confidence': X.XX}`

**Metric to report in DONE.md:** `val_accuracy = X.XX`, parameter count, 4 inference results, checkpoint filename

---

## Assignment 4 — Research: Read AlexNet Paper + Implement LRN + Architecture Comparison Table

**Type:** Research and design  
**Prior concepts:** Lectures 2–7 (all prior architectures and concepts)

### Part A: Read AlexNet Paper (Sections 3 & 4)
Read: https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf

Focus on: Section 3.1 (ReLU), 3.3 (LRN), 3.4 (Overlapping pooling), 4.1 (Augmentation), 4.2 (Dropout)

### Part B: Implement Local Response Normalization

```python
def local_response_normalization(feature_map, n=5, alpha=1e-4, beta=0.75, k=2.0):
    """
    Implement LRN as described in AlexNet Section 3.3.
    
    b[x,y,i] = a[x,y,i] / ( k + alpha * sum(a[x,y,j]^2) )^beta
    
    where j ranges from max(0, i - n//2) to min(N-1, i + n//2)
    
    feature_map: np.ndarray shape (H, W, C)
    Returns: normalized feature map, same shape
    """
    ...
```

Test it:
1. Create a synthetic `(14, 14, 96)` feature map (random values in [0, 3])
2. Apply LRN with AlexNet's default parameters (`n=5, alpha=1e-4, beta=0.75, k=2`)
3. Verify the output is always smaller than the input (normalization reduces values)
4. Print: input max, output max, reduction ratio

### Part C: Build the Architecture Comparison Table

Create a comprehensive table comparing all architectures you've studied (Lectures 1–7):

```
Architecture  | Year | Params   | Depth | Kernel  | Pooling | Regularization | ImageNet top-5
--------------|------|----------|-------|---------|---------|----------------|---------------
LeNet-5       | 1998 | ~60K     | 5     | 5×5     | AvgPool | None           | N/A (MNIST)
AlexNet       | 2012 | ~60M     | 8     | 11→5→3  | MaxPool | Dropout + LRN  | 15.3%
Your backbone | 2024 | ???      | ???   | 3×3     | MaxPool | ???            | N/A (L5 A3)
```

Also answer (in comments):
1. In Section 3.3, AlexNet says LRN "aids generalization." Later architectures (VGGNet 2014) abandoned LRN saying it "does not improve performance." What does this tell you about trusting ablation claims from single-paper experiments?
2. AlexNet uses 11×11 kernels in the first layer. Why? What was the constraint driving this choice that doesn't apply to modern architectures on smaller inputs?

**Metric to report in DONE.md:** The comparison table, LRN test output (input max / output max / ratio), and one-sentence answer to question 2.
