# Lecture 12 — Assignments: U-Net and Image Segmentation

> Gate rule: all 4 assignments submitted before Lecture 13 opens.
> Each assignment uses a DIFFERENT self-driving segmentation use case.
> Concept mixing from Lectures 8-11 throughout.

---

## Assignment 1 — Reproduce: Build U-Net from Scratch + Skip Connection Math

**Type:** Reproduce from scratch  
**Prior concepts:** Lecture 3 (output size formula), Lecture 9 (skip connections — though ResNet ADDS, U-Net CONCATENATES), Lecture 11 (Conv2DTranspose math)  
**Self-driving use case:** Binary drivable-road segmentation — "is this pixel road or not road?"

### Task

Build the full U-Net architecture from scratch using Keras functional API. Verify the skip connection shapes match at every level.

**Part A: Implement the `conv_block` helper (from the slides)**

```python
def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    return x
```

**Part B: Build the full U-Net for 128×128×3 input**

Five encoder levels, bottleneck, five decoder levels, final 1×1 conv to N classes. Use `padding='same'` throughout to keep skip-connection shapes matched.

**Part C: Skip connection shape verification**

For each decoder level, print the shapes BEFORE concatenation. They must match in (H, W) — only channels differ.

```
Decoder level | up-conv output | encoder skip output | concat output
--------------|----------------|---------------------|----------------
4 (bottleneck → level 4) | (16, 16, 512)    | (16, 16, 512)       | (16, 16, 1024)
3                         | (32, 32, 256)    | (32, 32, 256)       | (32, 32, 512)
2                         | (64, 64, 128)    | (64, 64, 128)       | (64, 64, 256)
1                         | (128, 128, 64)   | (128, 128, 64)      | (128, 128, 128)
```

**Part D: Train on synthetic drivable-road data**

Generate `(128, 128, 3)` images with a synthetic road:
- Class 0 (background): grass / sky / buildings
- Class 1 (road): grey horizontal stripe in the lower half

Create matching `(128, 128)` integer-encoded masks (0 = background, 1 = road).

Train for 20 epochs with `sparse_categorical_crossentropy` loss. Report IoU per class.

**Required output:**
1. `model.summary()` — verify ~31M parameters
2. Shape verification table for all 4 skip connections
3. Final training and validation IoU
4. Side-by-side visualization: input image + ground-truth mask + predicted mask (save as `outputs/lec12_a1_segmentation.png`)

**Metric to report in DONE.md:** Total parameters, final IoU, visual comparison.

---

## Assignment 2 — Experiment: Skip Connections vs No Skip Connections

**Type:** Modify and measure  
**Prior concepts:** Lecture 9 (ResNet's skip connections), Lecture 11 (encoder-decoder concept), Lecture 12 (concatenation skip)  
**Self-driving use case:** Lane line segmentation — fine spatial precision required

### Task

Build TWO segmentation models:
1. **Plain encoder-decoder** (NO skip connections from encoder to decoder)
2. **U-Net** (full skip connections)

Train both on synthetic lane line data. Measure how much skip connections help.

**Lane line dataset:**
- Class 0 (background): random texture (asphalt-like noise)
- Class 1 (lane line): thin (2-3 pixel) bright horizontal/vertical line

The line is THIN — fine spatial detail matters. Skip connections should help dramatically.

**Architecture A (plain encoder-decoder):**
```python
def build_plain_ed(input_shape=(128, 128, 3), n_classes=2):
    # Encoder: 4 levels of conv_block + maxpool
    # Bottleneck: 1 conv_block
    # Decoder: 4 levels of Conv2DTranspose + conv_block (NO concat with encoder)
    # Final 1×1 conv to n_classes
    ...
```

**Architecture B (U-Net):**
Same as A1 — with skip connections.

**Required comparison table:**
```
Model                | Params  | Train Time | Val Loss | Val Pixel Acc | Val IoU
---------------------|---------|------------|----------|---------------|--------
Plain ED (no skip)   | XX,XXX  | Xs         | 0.XX     | 0.XX          | 0.XX
U-Net (with skip)    | XX,XXX  | Xs         | 0.XX     | 0.XX          | 0.XX
Δ improvement        | -       | -          | XX       | XX            | XX
```

**Save predictions side by side** for the same test image:
- `outputs/lec12_a2_plain_prediction.png`
- `outputs/lec12_a2_unet_prediction.png`

The U-Net's prediction should show sharper, more accurate lane boundaries.

**Answer in comments:**
1. By how much did skip connections improve IoU?
2. Visually, which prediction has sharper edges?
3. For lane detection in production, is U-Net worth the extra implementation complexity?

**Metric to report in DONE.md:** Full table; one sentence justifying choice of architecture.

---

## Assignment 3 — Pipeline: Build `modules/segmentor.py`

**Type:** Integrate into the self-driving pipeline  
**Prior concepts:** Lectures 5/8/9 (backbone interfaces), Lecture 11 (Conv2DTranspose), Lecture 12 (U-Net)  
**Self-driving use case:** Multi-class semantic scene parsing — drivable road + vehicles + pedestrians + sky

### Task

Build `modules/segmentor.py` — a U-Net based segmentor for the self-driving pipeline. It produces per-pixel class masks for downstream lane keeping and free-space estimation.

```python
# modules/segmentor.py

class DrivingSegmentor:
    """
    U-Net-based semantic segmentor for self-driving pipeline.
    Produces per-pixel class masks at the input resolution.
    """
    CLASSES = ['background', 'road', 'vehicle', 'pedestrian']
    PALETTE = np.array([
        [50, 50, 50],     # background → dark grey
        [128, 64, 128],   # road → purple (Cityscapes standard)
        [0, 0, 255],      # vehicle → blue (BGR)
        [255, 255, 0],    # pedestrian → yellow
    ], dtype=np.uint8)
    INPUT_SHAPE = (128, 128, 3)
    
    def __init__(self):
        self.model = None
    
    def build_model(self):
        """Build U-Net architecture from Assignment 1."""
        ...
    
    def train(self, X, y, epochs=20, validation_split=0.2):
        """Train with sparse_categorical_crossentropy + MeanIoU metric."""
        ...
    
    def predict_mask(self, bgr_image):
        """
        Input: BGR uint8 image (any size)
        Output: integer class mask, shape (H_input, W_input), dtype int32
                Original input resolution preserved (resized back via nearest-neighbor)
        """
        ...
    
    def colorize_mask(self, mask):
        """Apply self.PALETTE to convert integer mask → (H, W, 3) BGR image."""
        ...
    
    def visualize(self, bgr_image, alpha=0.5):
        """
        Run predict_mask, colorize, and alpha-blend with the original image.
        Returns a BGR image suitable for display.
        """
        ...
    
    def compute_iou(self, y_true, y_pred):
        """Per-class IoU + mean IoU for evaluation."""
        ...
    
    def save(self, path): ...
    def load(self, path): ...
```

**Test runner requirements:**

1. Generate a synthetic 4-class dataset (256 images, 128×128×3 + matching masks)
2. Train for 15 epochs
3. Compute per-class IoU and mIoU on val set
4. Print:
   ```
   Class       | IoU
   ------------|------
   background  | 0.XX
   road        | 0.XX
   vehicle     | 0.XX
   pedestrian  | 0.XX
   mIoU:       | 0.XX
   ```
5. Run `visualize()` on a test image → save the overlay as `outputs/segmentor_overlay.png`
6. Run on a HIGHER resolution test image (e.g., 256×256) — verify the mask is correctly resized back to 256×256 via nearest-neighbor
7. Save model: `checkpoints/segmentor.h5`

**Metric to report in DONE.md:** Per-class IoU table, mIoU, overlay PNG saved.

---

## Assignment 4 — Research: Read U-Net Paper + IoU Math + Class Imbalance

**Type:** Research and design  
**Prior concepts:** Lecture 6 (callbacks/augmentation), Lecture 9 (skip connections), Lecture 12 (segmentation evaluation)  
**Self-driving use case:** Pedestrian segmentation — heavy class imbalance (pedestrians are <2% of pixels)

### Part A: Read the U-Net paper

Read: https://arxiv.org/abs/1505.04597

Mandatory sections:
- Section 1 (Introduction) — motivation
- Section 2 (Network Architecture) — Figure 1 + the "copy and crop" explanation
- Section 3 (Training) — the weighted cross-entropy formula for imbalanced classes

### Part B: Implement IoU and Dice from scratch

```python
def iou_score(y_true, y_pred, num_classes):
    """
    Compute per-class IoU and mean IoU.
    
    y_true: (N, H, W) integer mask
    y_pred: (N, H, W) integer mask
    
    Returns: dict {class_idx: iou} + 'mean'
    """
    # For each class c:
    # intersection = sum((y_true == c) AND (y_pred == c))
    # union        = sum((y_true == c) OR  (y_pred == c))
    # iou_c        = intersection / (union + epsilon)
    ...

def dice_score(y_true, y_pred, num_classes):
    """
    Per-class Dice = 2 × intersection / (|pred| + |gt|)
    Returns: dict {class_idx: dice} + 'mean'
    """
    ...
```

Test on synthetic predictions:
- Perfect prediction: IoU and Dice should both be 1.0
- All zeros prediction (missing the foreground): IoU = 0 for foreground class
- 50% overlap: IoU = 1/3, Dice = 1/2 (verify the math)

### Part C: Class imbalance experiment

Create a HIGHLY IMBALANCED pedestrian dataset:
- Class 0 (background): 98% of pixels
- Class 1 (pedestrian): 2% of pixels (small synthetic figures)

Train TWO models:
1. **Cross-entropy only:** Standard `sparse_categorical_crossentropy`
2. **Weighted cross-entropy:** Class weights `{0: 1.0, 1: 49.0}` (inversely proportional to frequency)

Report:
```
Loss                      | Pixel Acc | mIoU | Pedestrian IoU | Pedestrian Recall
--------------------------|-----------|------|----------------|-------------------
Cross-entropy             | 0.XX      | 0.XX | 0.XX           | 0.XX
Weighted CE (w_ped=49)    | 0.XX      | 0.XX | 0.XX           | 0.XX
```

The standard CE model will likely have very high pixel accuracy (because predicting background everywhere gets 98%) but ZERO pedestrian IoU. The weighted version should have lower pixel accuracy but real pedestrian detection.

### Part D: Written analysis

1. Why does a U-Net use CONCATENATION for skip connections instead of ADDITION (like ResNet)? What is the advantage?

2. In the original paper, U-Net uses `padding='valid'` and crops encoder features before concatenation. Modern implementations use `padding='same'` to skip cropping. What's the trade-off?

3. For a self-driving pedestrian segmentation task with extreme class imbalance, what 3 techniques would you combine? (Hint: weighted loss + augmentation + something else)

4. The slides note that segmentation outputs have shape `(H, W, 1)` for binary and `(H, W, N)` for multi-class. For a 19-class Cityscapes model on 2048×1024 input, how many softmax-normalized values does the model produce per image?

**Metric to report in DONE.md:** IoU implementation verified on synthetic cases; class imbalance comparison table; answers to all 4 questions.
