# Lecture 12 — U-Net and Image Segmentation: Master Notes

> Until now, every model you built answered the question "**what** is in this image?" — classification. U-Net answers a fundamentally different question: "**where** is it, pixel by pixel?" — segmentation. For self-driving cars, this is the difference between knowing "there's a person in the frame" and knowing "this exact 84-pixel region IS a pedestrian." Segmentation is what makes lane-keeping, drivable-area detection, and depth-aware path planning possible.

---

## 1. Classification vs Segmentation — The Fundamental Difference

### Classification (everything before this lecture)
```
Input:  Image (H × W × 3)
Output: A single label or vector of class probabilities
         "This image contains a giraffe (probability 0.97)"
```

The output is one number per image. The CNN compresses the entire image into a feature vector, then a Dense layer outputs class probabilities.

### Segmentation (this lecture)
```
Input:  Image (H × W × 3)
Output: A label PER PIXEL — same height and width as the input
         A binary mask (H × W × 1) showing "this pixel is giraffe / not giraffe"
         Or a multi-class mask (H × W × N) showing the class index at each pixel
```

The output is a number PER PIXEL. The model must reason about location, not just content. This is also called **dense prediction** — every pixel gets a prediction.

### From the slides — the three example outputs

The slides show a giraffe image with three different segmentation outputs:

1. **Input (base):** Original RGB photograph, shape `(H, W, 3)` — e.g., `(300, 450, 3)`
2. **Binary mask:** A black-and-white image of shape `(H, W, 1)` — white pixels = giraffe, black = background. Used for "is this pixel an object of interest?"
3. **RGB / multi-class mask:** A coloured image of shape `(H, W, N)` where each pixel has N class scores. Different colours represent different classes (giraffe = yellow, sky = orange, water = blue, grass = green, etc.). Used for scene understanding.

### Why does the output shape matter?

**Binary segmentation:** `(H, W, 1)` — one sigmoid output per pixel. Binary cross-entropy loss.

**Multi-class segmentation:** `(H, W, N)` — softmax across N channels per pixel. Sparse/categorical cross-entropy loss.

For a 300×450 image with 4 classes, the output is `300 × 450 × 4 = 540,000` softmax-normalized values. Compare to classification's 4 values total. The model must produce 135,000× more outputs.

---

## 2. Why Do We Need Segmentation? (The Self-Driving Motivation)

The slides explicitly compare two pairs of dashcam frames:

**Top row (real photos):** Dashcam captures of an urban driving scene. We can see cars, road, sky, buildings, pedestrians — but the camera gives us only RGB pixels.

**Bottom row (segmentation maps):** Each pixel is coloured by its semantic class — purple for road, blue for car, green for vegetation, etc.

### Why is the segmentation map MORE useful than the raw image for self-driving?

A classifier can tell you "there are cars in this frame." But to PLAN A PATH, the car needs to know:
- Which pixels are drivable road (purple)
- Which pixels are obstacles (blue cars, yellow pedestrians)
- Which pixels are lane boundaries (white markings)
- Which pixels are sky / buildings (not navigable but not obstacles either)

Segmentation gives the planner a **pixel-precise map** of the world. Object detection gives bounding boxes around objects — too coarse for tight maneuvering. Classification gives only what's in the frame — useless for navigation. Segmentation is the right granularity.

### The 6 questions this lecture answers (from the slides)

1. **Difference** between normal classification and image segmentation — Section 1 above
2. **How this works** — the encoder-decoder pattern (Section 5)
3. **Architecture** — U-Net (Sections 6, 7)
4. **Applications** — self-driving, medical imaging, satellite imagery (Section 9)
5. **How to evaluate** — IoU, Dice (Section 8)
6. **Things to keep in mind while building architecture** — input/output shape matching, skip connection sizes (Section 7)

---

## 3. Generating Segmentation Training Data — From the Slides

### The data pipeline (slide diagram)

```
Base image (H × W × 3)
        ↓ (human annotator manually traces objects)
Binary mask (H × W × 1)       [object vs background]
        ↓ (multi-class annotation)
RGB / multi-class mask (H × W × N)
```

### The annotation process

From the slides: "**manually traced**". A human draws polygons around each object in the image. Each polygon gets a class label. Software converts the polygons into a per-pixel mask:
- For binary: 1 inside the polygon, 0 outside
- For multi-class: the polygon's class index at each pixel inside it

### One-hot encoding the multi-class mask (slide diagram)

The slide shows the 4-class mask being unfolded into 4 separate binary masks (one per class):
```
Multi-class mask (300 × 450)  [each pixel has integer 0-3]
              ↓
Channel 0:  giraffe mask  (300 × 450, binary 0/1)
Channel 1:  background mask
Channel 2:  water mask
Channel 3:  sky mask
              ↓
Stack:  (300 × 450 × 4)   [one-hot encoded mask]
```

For training, the loss function compares the model's softmax output `(300, 450, 4)` against this ground-truth one-hot mask `(300, 450, 4)`. Sparse cross-entropy is computed per-pixel and averaged.

### Public segmentation datasets relevant to self-driving

- **Cityscapes:** 5,000 finely-annotated urban driving images, 30 classes
- **KITTI:** Stereo pairs with semantic + instance annotations
- **BDD100K:** 100,000 dashcam videos with 10 classes
- **A2D2 (Audi):** 41,000 labeled images, 38 semantic classes
- **Mapillary Vistas:** 25,000 high-resolution images, 152 classes

---

## 4. Why Traditional CNNs CAN'T Do Segmentation

### The fundamental problem (from the slides)

A traditional CNN downsamples through MaxPool:
```
Input: 64×64×3
  ↓ Conv(3×3, same)  → 64×64×N
  ↓ MaxPool(2×2)     → 32×32×N      ← HALVED
  ↓ Conv(3×3, same)  → 32×32×M
  ↓ MaxPool(2×2)     → 16×16×M      ← HALVED AGAIN
  ↓ ...
  ↓ Final: 7×7×512    [the embedded representation of the original image]
  ↓ Flatten + Dense
Output: vector of class probabilities
```

The slide annotation says: **"down sizing the images as you do max pool."**

By the time we reach the deep features, spatial resolution has been destroyed. A 7×7×512 feature map cannot be reshaped back into the original 64×64×3 image — too much spatial information has been thrown away.

For segmentation, we need to PRESERVE spatial information so we can predict per-pixel labels.

### The slide quote

> "The embedder representation of all the content of the original image"

The final encoder output IS a rich semantic representation — it knows what objects are in the image. But it has lost WHERE they are.

---

## 5. The Encoder-Decoder Pattern (The General Solution)

### Two halves of one network

**Encoder:** A traditional CNN that downsamples. Extracts increasingly abstract features. Loses spatial resolution but gains semantic understanding.

**Decoder:** A network that UPSAMPLES (using Conv2DTranspose from Lecture 11). Reconstructs spatial resolution. Predicts per-pixel labels at the original input size.

```
Input (H, W, 3)
        │
   ┌────▼────┐
   │ ENCODER │   downsampling (Conv + MaxPool)
   │   ▼     │   - traditional CNN backbone
   │  ▼      │   - shrinks spatial dims, deepens channels
   │ ▼       │
   │bottleneck   most abstract features, lowest spatial res
   │ ▲       │
   │  ▲      │   upsampling (Conv2DTranspose / UpSampling2D)
   │   ▲     │   - traditional conv "in reverse"
   │ DECODER │   - grows spatial dims, narrows channels
   └────▲────┘
        │
Output (H, W, N)   per-pixel class probabilities
```

From the slides: **"Encoder decoder arch → conv transpose (of the channels)"**

### Two ways to upsample in the decoder

1. **`Conv2DTranspose`:** Learnable upsampling (Lecture 11). Has learnable parameters; can produce checkerboard artifacts.
2. **`UpSampling2D` + `Conv2D`:** Fixed upsampling followed by a learnable conv. No checkerboard issues, but slightly more parameters.

The original U-Net paper uses Conv2DTranspose ("up-conv 2×2" in their diagram).

### Why simple encoder-decoder is not enough

A pure encoder-decoder loses fine spatial detail during downsampling. The decoder must reconstruct sharp edges from low-resolution feature maps — like reconstructing a high-res photo from a thumbnail. Result: blurry, imprecise segmentation masks.

**U-Net's innovation is the skip connections** that route fine-detail features from the encoder to the matching decoder layer.

---

## 6. U-Net — The Architecture in Full

### Origin
**Paper:** "U-Net: Convolutional Networks for Biomedical Image Segmentation" — Ronneberger, Fischer, Brox (2015)
**Task:** Medical image segmentation (originally cell membrane segmentation)
**Input in paper:** 572×572 grayscale (medical microscopy images)
**Output in paper:** 388×388 segmentation map (2 classes)

The architecture is shaped like the letter **U** — encoder going down on the left, decoder going up on the right, with horizontal skip connections at each level.

### The U-Net diagram (annotated)

```
Input (572×572, 1)
   │
   ├── Conv 3×3, 64 → Conv 3×3, 64   → (568×568×64)  ─── COPY ──┐
   │     ↓ MaxPool 2×2 → (284×284×64)                            │
   │                                                              │
   ├── Conv 3×3, 128 → Conv 3×3, 128 → (280×280×128) ─ COPY ─┐  │
   │     ↓ MaxPool 2×2 → (140×140×128)                        │  │
   │                                                           │  │
   ├── Conv 3×3, 256 → Conv 3×3, 256 → (136×136×256) ─ COPY ┐│  │
   │     ↓ MaxPool 2×2 → (68×68×256)                         ││  │
   │                                                          ││  │
   ├── Conv 3×3, 512 → Conv 3×3, 512 → (64×64×512) ─ COPY ┐  ││  │
   │     ↓ MaxPool 2×2 → (32×32×512)                       │  ││  │
   │                                                        │  ││  │
   ▼ BOTTLENECK                                             │  ││  │
   Conv 3×3, 1024 → Conv 3×3, 1024 → (28×28×1024)          │  ││  │
   │                                                        │  ││  │
   ▲ ↑ up-conv 2×2 (stride 2) → (56×56×512)                │  ││  │
   │ CONCAT with copied encoder output ────────────────────┘  ││  │
   ├── Conv 3×3, 512 → Conv 3×3, 512                          ││  │
   │                                                           ││  │
   ▲ ↑ up-conv 2×2 → (104×104×256)                            ││  │
   │ CONCAT with copied encoder output ───────────────────────┘│  │
   ├── Conv 3×3, 256 → Conv 3×3, 256                            │  │
   │                                                             │  │
   ▲ ↑ up-conv 2×2 → (200×200×128)                              │  │
   │ CONCAT with copied encoder output ─────────────────────────┘  │
   ├── Conv 3×3, 128 → Conv 3×3, 128                                │
   │                                                                 │
   ▲ ↑ up-conv 2×2 → (392×392×64)                                   │
   │ CONCAT with copied encoder output ─────────────────────────────┘
   ├── Conv 3×3, 64 → Conv 3×3, 64
   │
   └── Conv 1×1, 2 → (388×388×2)   ← Output: per-pixel class scores
```

### The four arrow types (legend from the slides)

- **Blue → conv 3×3, ReLU:** Standard convolutional block
- **Gray → copy and crop:** The skip connection — copies encoder features to the matching decoder level
- **Red ↓ max pool 2×2:** Downsampling step (between encoder blocks)
- **Green ↑ up-conv 2×2:** Conv2DTranspose with stride=2 (between decoder blocks)
- **Teal → conv 1×1:** Final classification layer (channels → number of classes)

### The encoder side (contracting path)

From the slides: "**half the (spatial) size, double the channels**" at each encoder level. The standard CNN pattern.

| Level | Spatial dims | Channels | Operation |
|-------|------------- |----------|-----------|
| 1 | 572 → 568 | 1 → 64 | 2× Conv 3×3 (valid) |
| Pool 1 | 568 → 284 | 64 | MaxPool 2×2 |
| 2 | 284 → 280 | 64 → 128 | 2× Conv 3×3 |
| Pool 2 | 280 → 140 | 128 | MaxPool 2×2 |
| 3 | 140 → 136 | 128 → 256 | 2× Conv 3×3 |
| Pool 3 | 136 → 68 | 256 | MaxPool 2×2 |
| 4 | 68 → 64 | 256 → 512 | 2× Conv 3×3 |
| Pool 4 | 64 → 32 | 512 | MaxPool 2×2 |
| 5 (bottleneck) | 32 → 28 | 512 → 1024 | 2× Conv 3×3 |

### The bottleneck

The deepest level — `28×28×1024`. This contains the most abstract semantic features. It's the "embedded representation" with the maximum receptive field but lowest spatial resolution.

### The decoder side (expansive path)

Mirror image of the encoder. At each level:
1. **Up-conv 2×2** (Conv2DTranspose, stride=2): Spatial size doubles, channels halve.
2. **Crop + Concatenate** the skip connection from the corresponding encoder level.
3. **2× Conv 3×3** to fuse the concatenated features.

| Level | Spatial dims | Channels | Operation |
|-------|------------- |----------|-----------|
| Bottleneck out | 28×28 | 1024 | — |
| Up-conv 1 | 28 → 56 | 1024 → 512 | Conv2DTranspose 2×2 stride 2 |
| Concat | 56 | 512 + 512 | crop encoder level 4 (64→56) + concat |
| Conv block | 56 → 52 | 1024 → 512 | 2× Conv 3×3 (valid) |
| Up-conv 2 | 52 → 104 | 512 → 256 | Conv2DTranspose |
| ... | ... | ... | ... |
| Final conv | 388×388 | 64 → 2 | Conv 1×1 (channel reduction to N classes) |

---

## 7. Skip Connections in U-Net — The Magic

### The problem skip connections solve

During encoding, MaxPool throws away spatial detail. By the bottleneck, exact pixel positions are unknown — only abstract "what" remains.

The decoder must produce pixel-precise output. Where does it get the spatial information back?

### The answer: skip connections from the encoder

At each decoder level, U-Net **concatenates** the corresponding encoder feature map (carrying spatial detail) with the upsampled decoder features (carrying semantic understanding).

```
Decoder Level k:
  upsampled_from_below + encoder_level_k_features → fused features
       ↑                        ↑
   has SEMANTICS            has SPATIAL DETAIL
   (what)                   (where)
```

### Why CONCATENATE instead of ADD (like ResNet)?

From the slides: **"trying to match the shape, concatenate"**

In ResNet, the skip path output is **added** elementwise to the conv path. Both have the same shape, and addition merges them into the same channel space.

In U-Net, the skip path output is **concatenated** along the channel dimension. If encoder has 512 channels and decoder has 512 channels (after up-conv), concatenation gives 1024 channels. The subsequent Conv 3×3 then learns how to fuse the encoder's detail features with the decoder's semantic features.

This is more expressive than ResNet's addition — the network LEARNS how to combine the two streams via the post-concat conv. Adding forces them to share a single representation.

### Why "copy AND crop"?

In the paper's diagram, the gray arrows say "copy and crop". With `padding='valid'` convs, the encoder output is slightly larger than the decoder upsample output (e.g., encoder 64×64, decoder upsample 56×56). To concatenate they must match — so the encoder features are CENTER-CROPPED from 64×64 to 56×56.

Modern U-Net implementations (most TensorFlow/Keras versions) use `padding='same'` throughout, which makes encoder and decoder shapes match exactly. No cropping needed — just concatenate.

---

## 8. Loss Functions and Evaluation

### Loss functions for segmentation

**Binary segmentation:** `binary_crossentropy` applied per-pixel. The output is `(H, W, 1)` sigmoid; the target is `(H, W, 1)` binary mask.

**Multi-class segmentation:** `sparse_categorical_crossentropy` for integer-encoded masks, or `categorical_crossentropy` for one-hot encoded. Output is `(H, W, N)` softmax; target is `(H, W)` integer or `(H, W, N)` one-hot.

**Dice loss / IoU loss:** Used when classes are heavily imbalanced (e.g., medical imaging where the "lesion" class is 1% of pixels). Cross-entropy can be dominated by the majority class. Dice/IoU directly optimize the overlap metric.

### Evaluation: Intersection over Union (IoU)

From the slides: **"IoU → Intersection over Union"**, and the values are in `[0, 1]`.

```
IoU = |prediction ∩ ground_truth| / |prediction ∪ ground_truth|
```

For binary segmentation:
- `intersection`: number of pixels where both prediction and ground truth are 1 (true positives)
- `union`: number of pixels where either is 1 (TP + FP + FN)

```
IoU = TP / (TP + FP + FN)
```

**Range:** 0 (no overlap) to 1 (perfect match).

### Why IoU instead of accuracy?

If 95% of pixels are background, a model predicting "background" everywhere gets 95% pixel accuracy but 0% IoU on the foreground class. IoU directly measures how well the predicted region matches the true region — the metric that actually matters for segmentation.

### Mean IoU (mIoU)

For multi-class segmentation: compute IoU per class, then average. Cityscapes benchmarks report mIoU across all 19 evaluation classes — this is the canonical metric for self-driving segmentation.

### Dice coefficient (related but distinct)

```
Dice = 2 × |pred ∩ gt| / (|pred| + |gt|) = 2×TP / (2×TP + FP + FN)
```

Always slightly higher than IoU. Used heavily in medical imaging. Related to F1 score for binary classification.

---

## 9. U-Net Applications and Variants

### Self-driving applications

| Task | What's segmented |
|------|------------------|
| Lane detection | "lane line" vs "everything else" — binary |
| Drivable area | Road / sidewalk / curb / obstacle — multi-class |
| Semantic scene parsing | 19+ Cityscapes classes |
| Free-space estimation | "drivable" vs "not drivable" binary mask |
| Depth-aware segmentation | Per-pixel semantic class AND depth value |

### Other domains

**Medical imaging:** The original U-Net paper. Cell membrane, tumor, organ segmentation. Heavy class imbalance → Dice loss commonly used.

**Satellite imagery:** Building footprints, road network extraction, deforestation tracking, crop yield estimation.

**Microscopy:** Counting cells, tracking neurites, organelle identification.

**Industrial defect detection:** Per-pixel mask of cracks, scratches, rust on manufactured parts.

### U-Net variants

- **U-Net++:** Nested skip connections at multiple depths. Better gradient flow.
- **Attention U-Net:** Attention gates on skip connections — learn which encoder features matter.
- **U-Net 3D:** Voxel-level segmentation for medical CT/MRI volumes.
- **Residual U-Net:** Replace each conv block with a residual block (Lecture 9). Trains deeper U-Nets.
- **TransUNet:** Combines U-Net with Vision Transformers in the bottleneck. State-of-the-art on medical benchmarks.

---

## 10. Building a Minimal U-Net in Keras

### The conv_block helper (from the slide)

```python
def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    return x
```

Each encoder/decoder level uses two 3×3 convolutions back-to-back. The slide shows this explicitly: `x = add(Conv2D)(x); x = add(Conv2D)(x); return x`.

### Full minimal U-Net (for 128×128×3 input → N classes)

```python
def build_unet(input_shape=(128, 128, 3), n_classes=4):
    inputs = tf.keras.Input(shape=input_shape)
    
    # Encoder (contracting path) — same padding so shapes match for skip concat
    c1 = conv_block(inputs, 64)           # (128, 128, 64)
    p1 = layers.MaxPooling2D(2)(c1)       # (64, 64, 64)
    
    c2 = conv_block(p1, 128)              # (64, 64, 128)
    p2 = layers.MaxPooling2D(2)(c2)       # (32, 32, 128)
    
    c3 = conv_block(p2, 256)              # (32, 32, 256)
    p3 = layers.MaxPooling2D(2)(c3)       # (16, 16, 256)
    
    c4 = conv_block(p3, 512)              # (16, 16, 512)
    p4 = layers.MaxPooling2D(2)(c4)       # (8, 8, 512)
    
    # Bottleneck
    bn = conv_block(p4, 1024)             # (8, 8, 1024)
    
    # Decoder (expansive path)
    u4 = layers.Conv2DTranspose(512, 2, strides=2, padding='same')(bn)   # (16, 16, 512)
    u4 = layers.concatenate([u4, c4])                                     # (16, 16, 1024)
    d4 = conv_block(u4, 512)                                              # (16, 16, 512)
    
    u3 = layers.Conv2DTranspose(256, 2, strides=2, padding='same')(d4)   # (32, 32, 256)
    u3 = layers.concatenate([u3, c3])                                     # (32, 32, 512)
    d3 = conv_block(u3, 256)                                              # (32, 32, 256)
    
    u2 = layers.Conv2DTranspose(128, 2, strides=2, padding='same')(d3)   # (64, 64, 128)
    u2 = layers.concatenate([u2, c2])                                     # (64, 64, 256)
    d2 = conv_block(u2, 128)                                              # (64, 64, 128)
    
    u1 = layers.Conv2DTranspose(64, 2, strides=2, padding='same')(d2)    # (128, 128, 64)
    u1 = layers.concatenate([u1, c1])                                     # (128, 128, 128)
    d1 = conv_block(u1, 64)                                               # (128, 128, 64)
    
    # Final 1×1 conv: reduce channels to N classes
    outputs = layers.Conv2D(n_classes, 1, activation='softmax')(d1)       # (128, 128, n_classes)
    
    return tf.keras.Model(inputs, outputs, name='U-Net')
```

### Parameter count

For 4 classes on 128×128×3 input: about 31M parameters. Comparable to ResNet-50 but every parameter serves segmentation, not classification.

### Training

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss='sparse_categorical_crossentropy',  # integer-encoded targets
    metrics=['accuracy', tf.keras.metrics.MeanIoU(num_classes=4)]
)
```

For binary segmentation: `loss='binary_crossentropy'`, final activation `'sigmoid'` (1 output channel).

---

## 11. Inference — Predicting on a New Image

```python
# Single-image inference
def segment_image(model, bgr_image, n_classes=4):
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (128, 128)).astype(np.float32) / 255.0
    batch = np.expand_dims(resized, axis=0)
    
    # softmax_logits: (1, 128, 128, N)
    softmax_logits = model.predict(batch, verbose=0)[0]
    
    # Per-pixel class index: (128, 128)
    class_mask = np.argmax(softmax_logits, axis=-1)
    
    return class_mask, softmax_logits
```

### Visualizing the output

The output mask is integers `[0, N-1]`. To display:
```python
# Create a colour palette: one RGB colour per class
palette = np.array([[255, 0, 0],     # class 0: red
                    [0, 255, 0],     # class 1: green
                    [0, 0, 255],     # class 2: blue
                    [255, 255, 0]])  # class 3: yellow

# Apply palette: shape (H, W, 3)
colored_mask = palette[class_mask]
```

### Resizing back to original

The output is at the model's input resolution (128×128). To overlay on the original image (say 1920×1080), resize using `cv2.resize` with `cv2.INTER_NEAREST` to avoid blending class labels:
```python
mask_original_size = cv2.resize(class_mask, (1920, 1080), interpolation=cv2.INTER_NEAREST)
```

---

## 12. Connection to the Self-Driving Pipeline

```
dashcam_frame (224×224×3)
   ↓
backbone (any from Lectures 5-10) → scene classification
   ↓
modules/segmentor.py (THIS LECTURE) → per-pixel semantic mask
   - Lane lines, drivable road, vehicles, pedestrians, sky
   ↓
object detector (Lecture 17) → bounding boxes
   ↓
visualizer.py → overlaid annotations
   ↓
pipeline.py → full annotated frame + JSON metadata
```

The segmentor adds spatial precision that no classifier can provide. Combined with classification (Lectures 5-10) and detection (Lecture 17), the self-driving pipeline now has:
- **What's in the frame** (classification — Lectures 5-10)
- **Where the objects are precisely** (segmentation — Lecture 12)
- **Bounding boxes around discrete objects** (detection — Lecture 17)

These three perception primitives are the basis of every modern autonomous driving stack.
