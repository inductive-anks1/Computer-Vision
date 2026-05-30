# Lecture 13 — Master Notes: Object Detection and R-CNN

> "Take everything you learned about classification and make it work for *many* things in *one* image, with *boxes* around each thing." That is the entire object detection problem in one sentence.

---

## 0. Why this lecture matters for the self-driving stack

Until now you built classifiers (Lec 5–10), generators (Lec 11), and a segmentor (Lec 12). A classifier says *what* is in the image, a segmentor says *which pixel belongs to what*. Neither answers the question the autonomous-driving planner actually asks:

> "How many vehicles are in front of me, **where exactly** is each one, and how confident are we?"

That is the object detection question. Once you have boxes + labels + confidences per frame, the rest of the AV stack (tracking, prediction, planning) can finally run. R-CNN is the architecture that started the modern era of deep-learning-based detection — it is old (2014), slow, and largely replaced — but every single idea inside it (region proposals, CNN feature extraction per region, IoU-based labelling, bounding-box regression, NMS, mAP) survives in YOLO/DETR/SOTA today. **Learn it once here, and every modern detector becomes 70% review.**

---

## 1. The object detection family tree (where R-CNN sits)

```
                 OBJECT DETECTION
                /                \
        Old / Two-Stage         Modern / One-Stage
        ───────────────         ──────────────────
        R-CNN  (2014)           YOLO v1 (2016)
        Fast R-CNN (2015)       SSD     (2016)
        Faster R-CNN (2015)     YOLO v2…v11
                                RetinaNet, CenterNet
                                DETR / DINO-DETR
                                YOLOv8 / Co-DETR (SOTA)
```

- The **R-CNN line** (R-CNN → Fast R-CNN → Faster R-CNN) is "two-stage": first propose regions, then classify each.
- The **YOLO line** is "one-stage": predict boxes + classes in a single forward pass.
- Two-stage was historically more accurate; one-stage is faster. In 2024+ the gap is essentially closed and one-stage rules production.

**Where R-CNN matters today:** it is the *conceptual* ancestor. Anchor boxes, IoU labelling, NMS, mAP — all introduced or popularised here.

---

## 2. Classification vs. Localization vs. Detection — get this crystal clear

| Task | What the model outputs | How many objects? | How many classes? |
|------|----------------------|------------------|-------------------|
| **Classification** | one label | 1 (implicitly) | 1 of C |
| **Classification + Localization** | one label + one box | exactly 1 | 1 of C |
| **Detection** | many (label, box, score) tuples | unknown, varies per image | 1 of C per box |
| **Semantic segmentation** | per-pixel class map | — | per-pixel label |
| **Instance segmentation** | per-pixel mask *per object* | unknown | per-mask label |

### 2.1 Intuition — why detection is harder than the other three combined

- Classification: "Is this a cat?" → CNN says yes/no. Easy.
- Localization: "There is exactly ONE cat — where is it?" → CNN outputs `(x, y, w, h)` as a regression head alongside the class head. Still one fixed-size output.
- Detection: "How many cars? Where is each? Are there pedestrians? Bikes? Traffic lights?" → The number of outputs is **not known in advance**. This is the killer. Standard CNNs produce a fixed-size vector. We need an architecture that produces a *variable* number of structured outputs.

For a self-driving car, this is exactly the question:

> Dashcam frame → list of (class, bbox, confidence) where the list length is whatever the scene happens to contain.

---

## 3. How classification works (the launching pad)

Recap of the classification head you already know:

```
Input image (3 × 224 × 224)
       │ resize/square pad
       ▼
   Conv blocks  (extracts features — backbone, e.g. VGG16)
       │
       ▼
   Flatten  →  4096-dim feature vector
       │
       ▼
   Dense → C-way softmax
       │
       ▼
   Cross-entropy loss
```

**This is the building block we reuse everywhere.** Detection re-uses the conv backbone (feature extractor) and adds *two* heads on top: a classifier head and a *bounding-box regression* head.

### 3.1 Single-object localization architecture (the bridge to detection)

Before going to many-object detection, imagine forcing the image to contain exactly one object. Then we can just slap a regression head on top of the CNN:

```
Conv backbone → Flatten → 4096-d
                                ├── FC → softmax over C classes  → Cross-Entropy loss (classification)
                                └── FC → 4 numbers (x, y, w, h)  → MSE / Smooth-L1 loss (regression)

Total loss = alpha * CE_loss  +  beta * MSE_box_loss     (weighted sum)
```

This is sometimes called a **multi-task head**. The slides drew exactly this. The classification head sees `class scores` and computes cross-entropy; the regression head sees `(x, y, w, h)` and computes box-coordinate loss.

> **Why two losses?** They drive two different gradients into the shared backbone. The backbone learns features that are good for *both* knowing what the thing is and where its corners are.

#### Hard limitation
**It can detect only ONE object per image.** The output shape is fixed: 1 class probability vector + 1 box. The moment there are 2 cars in the dashcam frame, this architecture is dead.

---

## 4. Bounding-box representations — the small detail that trips everyone

A 2D axis-aligned bounding box is *just* four numbers. But which four?

### 4.1 Common formats

| Format | Tuple | Used by |
|--------|-------|---------|
| **Pascal VOC / x1y1x2y2** | `(x_min, y_min, x_max, y_max)` | most academic code |
| **COCO** | `(x_top-left, y_top-left, w, h)` — absolute pixels | COCO dataset, torchvision |
| **YOLO** | `(x_center, y_center, w, h)` — **normalised to [0,1]** by image size | YOLO family |
| **Center-form** | `(x_c, y_c, w, h)` — absolute pixels | many one-stage detectors |

Conversion between center-form and corner-form:
```
x1 = x_c - w/2
y1 = y_c - h/2
x2 = x_c + w/2
y2 = y_c + h/2
```

### 4.2 Axis-aligned vs. rotated boxes
The slide explicitly restricts us to **axis-aligned** boxes (edges parallel to image axes). Rotated / oriented bounding boxes (OBB) exist (aerial imagery, scene text, lidar-style detection) but R-CNN ignores them. For driving this is fine: 99% of cars/pedestrians/signs fit reasonably well in an axis-aligned box.

### 4.3 Why scaling matters
A box `(50, 80, 200, 300)` in pixels means *nothing* unless you know the image size. YOLO normalises to [0,1] so the box is invariant to resize. This is important when the same model has to run on dashcam frames of different resolutions.

---

## 5. Naive solution #1 — Sliding Window

> "If a CNN can classify one image, just *crop many windows*, classify each, and call the windows that say 'car' the detections."

Algorithm:
```
for window_size in [(64,64), (128,128), (256,256), ...]:           # multi-scale
    for y in range(0, H - win_h, stride):
        for x in range(0, W - win_w, stride):
            crop = image[y:y+win_h, x:x+win_w]
            crop = resize(crop, 224x224)
            class_scores = CNN(crop)
            if class_scores.max() > threshold:
                add (class, x, y, w, h, score) to detections
```

### 5.1 Why it does not work in practice

The slide spells it out:
1. **Each object is different** → no single window size fits all.
2. **Aspect ratio varies** (a truck is wide, a pedestrian is tall).
3. **Box width/height combinations are in the millions.**
4. **Multiple objects** mean we cannot stop at the first hit.
5. **Total positions** at a single scale on an H×W image with a w×h window are `(W - w + 1)(H - h + 1)`. Sum over all scales → on a 200x200 image, this easily blows past 100 million windows.

Increasing the stride helps — `stride=8` cuts compute 64x, but you still have tens of millions of CNN forward passes per image. **Unviable.**

### 5.2 The two levers we have to make it cheaper

The slide says: there are only two ways to speed this up.
1. **Smaller / shallower CNN** — limited, can't lose accuracy.
2. **Fewer inputs to the CNN** — i.e., don't run the CNN on *every* window. Only run it on windows *likely* to contain something.

> This second lever is the R-CNN idea: **replace the brute-force window grid with a smart proposal of ~2000 candidate boxes that are very likely to contain objects.**

---

## 6. R-CNN: the architecture

> Region-based CNN. Three modules:
> 1. A **region proposer** (selective search) — gives ~2000 candidate boxes per image.
> 2. A **CNN feature extractor** (AlexNet/VGG16) — produces a 4096-d vector for each candidate.
> 3. A bank of **class-specific linear SVMs** — one binary classifier per object class. Plus a **class-specific bounding-box regressor** to fine-tune box coordinates.

Original paper quote (Girshick 2014):

> "Our object detection system consists of three modules. The first generates category-independent region proposals. … The second is a large convolutional neural network that extracts a fixed-length feature vector from each region. The third is a set of class-specific linear SVMs."

### 6.1 Full pipeline at inference time

```
Input image
   │
   ▼
[1] Selective Search  ───► ~2000 region proposals (boxes, no class)
   │
   ▼
[2] For each proposal:
       crop → warp to 227x227 → CNN (AlexNet/VGG) → 4096-d feature vector
   │
   ▼
[3] For each proposal:
       feature vector → K binary SVMs → class scores (one per class)
       feature vector → K class-specific BB regressors → refined box
   │
   ▼
[4] Filter low-score predictions, then run NMS per class
   │
   ▼
Final detections: list of (class, refined_box, confidence)
```

---

## 7. Module 1 — Selective Search (the region proposer)

Selective Search is **not learned**. It's an old graph-based segmentation algorithm. Don't memorise the internals — understand the why.

### 7.1 The algorithm in 5 steps

1. **Over-segment** the image into ~hundreds of small regions using a classical graph-cut (Felzenszwalb segmentation).
2. **Compute similarity** between every pair of *adjacent* regions using four signals:
   - Colour similarity (histogram intersection of HSV)
   - Texture similarity (gradient histograms)
   - Size similarity (encourage small regions to merge first → balanced merging)
   - Shape compatibility (do they fit nicely into a single box?)
   - + linear combination of the above.
3. **Greedily merge** the most similar adjacent regions.
4. After each merge, recompute similarities for the new region and continue until everything is one region.
5. **Every region** seen during the merging process becomes a region proposal — including small early ones and large late ones. Box = tight axis-aligned rectangle around the region.

### 7.2 Why this works

Real-world objects tend to be **uniform in colour and texture inside, different from the background**. By starting from over-segmentation and merging similar areas, the *intermediate* boxes naturally hug real objects. Over millions of images, this hand-engineered heuristic produces ~2000 boxes per image with **recall ~ 98%** for ground-truth objects — meaning if you check all 2000 proposals you will find a good match for nearly every real object.

### 7.3 Output

- ~2000 boxes per image (the paper's default).
- **No class label** — Selective Search has zero idea what's in a box. It only flags "this rectangle is interesting."
- Wide variety of sizes and aspect ratios.

### 7.4 Cost
Slow. ~1.5 seconds per image on CPU. This becomes the bottleneck once you replace the rest of the pipeline (Faster R-CNN finally kills it).

---

## 8. Reshaping / warping proposals before the CNN

Each proposal is a different size. AlexNet's input is fixed at 227x227x3. So every proposal must be reshaped.

R-CNN's approach: **anisotropic warp with context padding**.
1. Take the proposal box.
2. Pad it on all sides by `p = 16` pixels (context — gives the CNN some surroundings).
3. Stretch (anisotropic — width and height scaled independently) to 227x227.

Distortion is severe (a 100x500 pedestrian becomes 227x227) but the CNN is *trained on warped crops* too, so it learns to compensate.

---

## 9. Module 2 — CNN feature extractor (and its training)

The CNN backbone (AlexNet in the original paper) takes a 227x227x3 warped crop and produces a 4096-d feature vector (from FC7 in AlexNet).

### 9.1 Two-step training of the CNN

#### Step A — Supervised pre-training (on ImageNet)
Use a standard ImageNet-pretrained classification network. **No detection data yet.** This gives a backbone that already knows basic shapes, textures, edges, parts.

#### Step B — Domain-specific fine-tuning (on the detection dataset)
Take that backbone, replace the final 1000-way ImageNet head with a **(K+1)-way** head (K detection classes + 1 background class), and continue training on warped region proposals from the detection dataset (PASCAL VOC).

#### Labelling proposals for fine-tuning

This is the heart of supervised detection training.

| IoU(proposal, GT box of class K) | Label assigned to the proposal |
|----------------------------------|-------------------------------|
| **>= 0.5** with any GT box | the class of that GT box |
| **< 0.5** with all GT boxes | background |

**Each mini-batch:** sample 32 positive proposals + 96 background proposals (1:3 ratio) → 128 examples. Why this skew? Because most proposals are background and we'd otherwise drown in negatives.

#### What is the loss?
Standard (K+1)-way softmax cross-entropy on the new head. Backprop fine-tunes the conv layers + FC layers.

### 9.2 Why we throw the softmax head away after training
After fine-tuning, R-CNN does **NOT** use this softmax for actual detection at test time. The fine-tuning is a *trick* to make the backbone produce good features for detection-style crops. The actual class predictions come from SVMs (see Module 3). Confusing? Yes. We'll explain why next.

---

## 10. Module 3 — Per-class linear SVM classifiers

After CNN fine-tuning, R-CNN trains **K independent binary SVMs** (one per class) using the 4096-d feature vectors as input.

### 10.1 Labels used for SVM training (different from fine-tuning!)

| Proposal type | SVM label for class K |
|---------------|---------------------|
| Ground-truth box of class K | **positive** |
| Proposal with IoU <= 0.3 with **all** GT boxes of class K | **negative** |
| Proposal with 0.3 < IoU < 1.0 | **ignored** during SVM training |

Notice this is *stricter* than the fine-tuning threshold (0.5) — only *exact* GT boxes are positive, and proposals must be quite "clean" to be negative. The "in-between" proposals are excluded because they would confuse the SVM (the box is partly right, partly wrong).

### 10.2 Hard negative mining

Most negatives (random background) are easy. To make the SVM strong, R-CNN does **hard negative mining**: after one pass of training, the system finds negatives that the SVM *misclassified as positive* with high confidence and adds them back as hard examples. Re-train. Repeat. Standard SVM technique.

### 10.3 Why SVM instead of just using the CNN softmax?

Both the slides and the paper explicitly call this out. Empirically the SVMs gave **a few percentage points of mAP** more than the softmax. Reasons (paper's own ablation):

1. **Different label definitions.** Softmax fine-tuning used `IoU >= 0.5` as positive, which is a loose definition (some 'positives' barely touch the object). SVM used GT-only positives. The cleaner labels let SVMs draw a tighter decision boundary.
2. **Hard negative mining** is built into SVM training but not into the CNN fine-tune.
3. **One-vs-all binary SVMs** are well-suited to detection: at test time you want a per-class confidence, not a normalized distribution over classes.
4. **Historical**: in 2014, training a deep CNN end-to-end with detection-style multi-task losses was poorly understood; SVMs were a safer, well-known classifier. Fast R-CNN (one year later) drops them and uses a softmax + smooth-L1 multi-task head — that approach now dominates.

**TL;DR — there is nothing fundamentally magical about SVMs here; they were the best-engineered piece in 2014. Every detector since uses softmax.**

---

## 11. Bounding-box regression — fixing imperfect proposals

Even the best Selective Search proposal rarely *exactly* hugs the object. A class-specific bounding-box regressor learns to **nudge** a proposal toward the ground truth.

### 11.1 The setup
Let
- `P = (P_x, P_y, P_w, P_h)` — the proposal box (center-form, where x,y are the box centre).
- `G = (G_x, G_y, G_w, G_h)` — the ground-truth box for the same object.

We want a transformation that turns P into G. R-CNN parameterises this with **four numbers t = (t_x, t_y, t_w, t_h)**:

```
t_x = (G_x - P_x) / P_w     ← horizontal shift, normalised by proposal width
t_y = (G_y - P_y) / P_h     ← vertical shift, normalised by proposal height
t_w = log(G_w / P_w)        ← log-scale width adjustment
t_h = log(G_h / P_h)        ← log-scale height adjustment
```

### 11.2 Why this parameterisation?

- **Translation is normalised by proposal size** → a 5-pixel shift means the same to a small box as a 50-pixel shift means to a large box. The regressor learns *relative* shifts, not absolute pixels, so it generalises across scales.
- **Log for width/height** → ensures predicted width/height stay positive (since we recover with `G_w = P_w * exp(t_w)`). Also, ratios feel additive in log space, which linear regressors handle well.

### 11.3 The model

A **separate linear regressor per class** (so K models, one for cars, one for pedestrians, etc.). Each regressor takes the 4096-d CNN feature (from the conv-pool5 layer of the backbone) and produces 4 numbers (t_x, t_y, t_w, t_h):

```
t = W_class * feature_vector + b_class       # plain ridge regression
```

Loss: ridge regression (MSE with L2 penalty on W).

### 11.4 Which proposals are used for regression training?

Only those with **IoU >= 0.6 with their GT box**. Why? Because the linear model assumes the proposal is *close* to the GT. If it's far away (IoU 0.2 — the box is barely on the object), no linear correction can save it. Throwing it out gives cleaner training data.

### 11.5 Recovering G from P + predicted t at inference time

```
G_x = P_w * t_x + P_x
G_y = P_h * t_y + P_y
G_w = P_w * exp(t_w)
G_h = P_h * exp(t_h)
```

This is the formula shown on the slide.

---

## 12. Putting Training Together — three independent stages

R-CNN training is **NOT end-to-end**. It is three separate stages:

1. **Stage 1 — Pre-train CNN** on ImageNet (1000-way classification). Standard.
2. **Stage 2 — Fine-tune CNN** on warped region proposals from the detection set, with (K+1)-way softmax. IoU >= 0.5 → class label; else background.
3. **Stage 3 — Train SVMs and BB regressors** on the 4096-d features extracted from the (now frozen) CNN. SVMs use stricter IoU rules (positive = GT only, negative = IoU <= 0.3). BB regressors use only IoU >= 0.6 proposals.

This staged training is one of R-CNN's biggest weaknesses (Fast R-CNN unifies stages 2 and 3 into a single multi-task loss).

---

## 13. NMS — Non-Maximum Suppression (the post-processing step)

After steps 1–3 you have, per image, *thousands* of `(class, refined_box, score)` predictions. Most of them overlap heavily — many proposals fire on the same car. NMS collapses them.

### 13.1 Algorithm (per class, independently)

```python
def nms(boxes, scores, iou_threshold=0.5):
    keep = []
    order = argsort(scores, descending=True)        # sort by confidence
    while order is not empty:
        best = order[0]
        keep.append(best)
        # compute IoU between 'best' and every other remaining box
        ious = iou(boxes[best], boxes[order[1:]])
        # drop boxes whose IoU with 'best' is too high (duplicates)
        order = [i for i in order[1:] if iou(best, i) < iou_threshold]
    return keep
```

### 13.2 Per-class vs. class-agnostic NMS
R-CNN runs NMS **per class**. A car detection and a pedestrian detection that overlap heavily are kept separately (one is a car, the other isn't).

Modern detectors sometimes use **class-agnostic NMS** — drop overlapping boxes regardless of class. This is more aggressive but works for one-stage detectors with strong class scores.

### 13.3 What threshold?
- Standard: `IoU > 0.5` → suppress.
- Higher threshold (0.7) → more boxes kept (risk of duplicates).
- Lower threshold (0.3) → more aggressive suppression (risk of missing tightly packed objects, e.g. cars in a parking lot).

### 13.4 Soft-NMS (variant)
Instead of *removing* a box, scale down its score proportionally to its IoU with the winner. Helps for tightly packed objects (relevant for crowded driving scenes).

---

## 14. IoU — Intersection over Union

You've seen IoU in segmentation (Lec 12). For detection it is the **single most important metric**.

```
IoU(A, B) = Area(A intersect B) / Area(A union B)
```

- 0 → no overlap.
- 1 → boxes coincide perfectly.
- 0.5 → conventional cutoff for "this prediction is correct."

### 14.1 What it is used for in R-CNN

1. **Labelling proposals** during fine-tune (IoU >= 0.5 → positive).
2. **Labelling proposals** during SVM training (positive = GT, negative = IoU <= 0.3).
3. **Selecting proposals** for BB-regression training (IoU >= 0.6).
4. **NMS** for duplicate suppression.
5. **Evaluation** — counting a detection as TP if IoU(pred, GT) >= 0.5.

### 14.2 Multiple-GT case
A proposal that overlaps two GT boxes is assigned the class of the GT with the **larger** IoU (slide shows mirror + airplane example).

---

## 15. mAP — Mean Average Precision (the benchmark metric)

How do we say one detector is better than another? mAP is the standard. Build it from precision/recall.

### 15.1 TP / FP / FN for detection

For a given class:
- **True positive** — predicted box with IoU >= 0.5 to a GT box (and the GT is not already matched to a higher-scored prediction).
- **False positive** — predicted box that didn't match a GT (either IoU < 0.5 or matched a GT already claimed).
- **False negative** — GT box that no prediction matched.

Note: there is no "true negative" in detection because the "negative" class is the entire empty background (infinitely many possible non-detections).

### 15.2 Precision and Recall

```
Precision = TP / (TP + FP)    ← of the boxes I drew, how many were right?
Recall    = TP / (TP + FN)    ← of the real objects, how many did I find?
```

### 15.3 Average Precision (AP) — area under PR curve, per class

For one class:
1. Sort all predictions for that class in the test set by confidence (descending).
2. Walk down the sorted list. At each step, compute precision and recall *up to that point*.
3. Plot precision vs. recall — the **PR curve**.
4. `AP = area under the PR curve`. Usually approximated as the **average of precisions at 11 recall levels** (0, 0.1, 0.2, …, 1.0) — the "11-point interpolation" in the slide.

### 15.4 mean AP (mAP)

```
mAP = (1 / K) * sum over classes of AP_class
```

Average AP across all K classes. Sometimes called mAP@0.5 to emphasise the IoU threshold used to define TP.

### 15.5 mAP@[0.5:0.95] (COCO-style)

COCO popularised the **stricter** variant: average mAP over IoU thresholds 0.50, 0.55, 0.60, …, 0.95.

```
mAP@0.5:0.95:0.05 = mean over 10 IoU thresholds of mAP at that threshold
```

This is **harder** because at IoU = 0.95, your predicted box must almost exactly cover the GT. It rewards detectors that produce *tight* boxes, not just *roughly right* boxes — critical for self-driving (a car detected at IoU 0.5 might overlap the wrong lane).

### 15.6 Why use AUC, not a single number?

A single precision and recall pair is meaningless without context — at what threshold? mAP integrates over all confidence thresholds, giving one number that captures *both* precision and recall at *all* operating points.

### 15.7 Quick worked example (from the slide)
- 1 image, 1 GT dog, predictions sorted by confidence: 0.9, 0.72, 0.68, 0.6.
- After NMS, IoU check:
  - 0.9 → IoU 0.7 → TP. Precision = 1/1 = 1.0. Recall = 1/1 = 1.0.
  - 0.72 → IoU 0.3 → FP. Precision = 1/2 = 0.5. Recall = 1/1 = 1.0.
  - …
- Plot the (recall, precision) pairs → AP ~ 0.58 for dogs.
- Repeat for cats → AP ~ 0.62.
- mAP@0.5 = (0.58 + 0.62) / 2 = 0.60. Done.

---

## 16. R-CNN — full summary picture

```
                        ┌───────────────────────────────────────────┐
                        │            Training Pipeline              │
                        │                                           │
ImageNet                │  Pre-train CNN on 1000-way classification │
                        │                                           │
detection set           │  Fine-tune CNN on warped proposals        │
                        │     (K+1)-way softmax                     │
                        │     IoU >= 0.5 → class K else background  │
                        │                                           │
detection set           │  Extract 4096-d features for all          │
                        │  proposals (CNN now frozen)               │
                        │                                           │
                        │  Train K binary SVMs                      │
                        │     positive = GT box                     │
                        │     negative = IoU <= 0.3                 │
                        │     + hard negative mining                │
                        │                                           │
                        │  Train K class-specific BB regressors     │
                        │     trained only on proposals             │
                        │     with IoU >= 0.6 with GT               │
                        └───────────────────────────────────────────┘

                        ┌───────────────────────────────────────────┐
                        │            Inference Pipeline             │
                        │                                           │
   image                │  Selective Search → ~2000 proposals       │
                        │  Warp each to 227x227                     │
                        │  CNN forward → 4096-d feature             │
                        │  K SVMs → K scores per proposal           │
                        │  BB regressor for top class → refined box │
                        │  Per-class NMS → final detections         │
                        └───────────────────────────────────────────┘
```

---

## 17. R-CNN results and limitations

### 17.1 Results (Pascal VOC 2010)
- R-CNN ~ **53.7% mAP** vs. ~33% mAP for previous best (DPM).
- A massive jump — first detector to use deep features end-to-end. This launched the modern era.

### 17.2 The four mortal flaws of R-CNN

1. **Three-stage training is brittle and slow.** Fine-tune CNN, then train SVMs, then train regressors. Each stage requires storing features to disk.
2. **Hundreds of gigabytes of disk space.** Feature vectors for every proposal of every image (5,000 images x 2,000 proposals x 4096 floats ~ 40 GB just for VOC).
3. **Painfully slow at test time.** Selective Search ~ 1.5 s. CNN forward × 2000 proposals × ~25 ms ~ 47 s per image on GPU. **~49 s total per image.** No hope of real-time.
4. **Selective Search is fixed.** Not learned — if it misses an object the rest of the system has no chance.

---

## 18. Fast R-CNN (2015) — fixing flaws 1, 2, 3

Three changes:

1. **Run the CNN once on the whole image**, not once per proposal. This is the *huge* compute saving.
2. **RoI Pooling** — take any-sized region in the conv feature map and pool it down to a fixed grid (e.g. 7x7). This lets the FC layers ingest variable-sized RoIs.
3. **Single multi-task head** — replace SVMs + regressor with a softmax classification + smooth-L1 box regression, trained jointly with the CNN.

```
Input image
   │
   ▼
Full-image CNN backbone (1 forward pass!) → feature map (e.g. 14x14x512)
   │
   ▼
For each proposal (from Selective Search):
    project box into feature-map coords
    RoI Pool → 7x7x512 fixed-size feature
    FC layers
       ├── (K+1)-way softmax  → class score
       └── 4K-way regression  → per-class box deltas
   │
   ▼
NMS → detections
```

### 18.1 RoI Pooling explained

- Suppose the conv feature map is 25x40xC and the proposal is `(x1=4, y1=6, x2=18, y2=22)` in feature-map coordinates.
- Target output: 2x2xC grid.
- Split the RoI into a 2x2 grid of sub-windows (~7x8 each).
- Apply max-pool inside each sub-window.
- Output is exactly 2x2xC regardless of input RoI size.

### 18.2 Quantisation problem

RoI Pooling rounds the float box coordinates to integer feature-map cells (because feature-map cells are discrete). For a 16x downsampled feature map, a 1-pixel error in feature space = 16-pixel error in image space. Small for cars; significant for small objects (traffic signs at distance). Mask R-CNN later introduced **RoI Align** which uses bilinear interpolation to avoid quantisation.

### 18.3 Multi-task loss

```
L = L_cls(p, u) + lambda * [u >= 1] * L_loc(t_u, v)

L_cls(p, u)   = -log p_u                          # softmax cross-entropy
L_loc(t, v)   = sum over (x,y,w,h) of smooth_L1(t_i - v_i)
smooth_L1(x)  = 0.5 x^2     if |x| < 1
              = |x| - 0.5   otherwise
```

- `p` = predicted class distribution, `u` = true class.
- `t` = predicted box deltas, `v` = target deltas.
- `[u >= 1]` = 1 if this RoI is a foreground class, 0 if background (don't regress on background — there's no GT box).
- Smooth-L1 is more robust to outlier deltas than pure MSE.

### 18.4 Result: 25x faster than R-CNN, slightly better mAP.

| | Proposal time | Per-image inference (without proposals) | Total |
|---|---|---|---|
| R-CNN | 1.5 s | 47 s | 48.5 s |
| Fast R-CNN | 1.5 s | 0.3 s | 1.8 s |

But notice: **Selective Search is still ~1.5 s** — it's now the bottleneck. Time for Faster R-CNN.

---

## 19. Faster R-CNN (2015) — kill Selective Search with the RPN

Idea: **let the CNN itself propose regions.** Replace Selective Search with a tiny network — the **Region Proposal Network (RPN)** — that slides over the feature map and predicts "is there an object here?" + "how should the anchor be shifted?".

### 19.1 Anchor boxes — the key new concept

At each spatial location of the feature map, the RPN doesn't predict one box. It predicts deltas for **K pre-defined anchor boxes** centred on that location. Each anchor has a fixed (scale, aspect ratio). Standard set: K = 9 anchors per location → 3 scales x 3 aspect ratios.

```
Anchor sizes (image-space)              Aspect ratios
        ┌─────┐                           1:1
        │ 128 │                           1:2 (tall - pedestrian)
        ├─────┤                           2:1 (wide - vehicle, truck)
        │ 256 │
        ├─────┤
        │ 512 │
        └─────┘
```

For each anchor at each location, RPN predicts:
- 2 scores: foreground / background probability (objectness).
- 4 numbers: (t_x, t_y, t_w, t_h) box deltas to nudge the anchor.

On a 60x40 feature map with K=9 anchors → 60 x 40 x 9 = **21,600 anchor boxes per image**. After confidence thresholding + NMS, this is trimmed to ~300 proposals — the input to the Fast R-CNN head.

### 19.2 Labelling anchors (training the RPN)

| IoU(anchor, GT) | Label |
|----------------|------|
| >= 0.7 OR the highest-IoU anchor for that GT | positive (foreground) |
| <= 0.3 with all GTs | negative (background) |
| Else | ignored |

Notice the "OR highest-IoU" rule: it guarantees every GT object gets at least one positive anchor, even if all anchors have low IoU (catches small or unusual objects).

### 19.3 RPN loss

Identical structure to Fast R-CNN's multi-task loss but at the anchor level:

```
L_RPN = L_cls (binary fg/bg) + lambda * L_reg (smooth-L1 on anchor deltas)
```

### 19.4 Speed

| | Proposal time | Per-image inference | Total | Speedup vs R-CNN |
|---|---|---|---|---|
| R-CNN | 1.5 s (SS) | 47 s | 48.5 s | 1x |
| Fast R-CNN | 1.5 s (SS) | 0.3 s | 1.8 s | ~25x |
| **Faster R-CNN** | **10 ms (RPN)** | 0.19 s | 0.20 s | **~250x** |

200 ms per image ~ **5 FPS** — fast enough for offline processing but still not real-time. YOLO/SSD push past 30 FPS.

### 19.5 Why RPN is faster than Selective Search

- RPN shares the same conv backbone with Fast R-CNN. The conv features are already computed — RPN is just two extra 1x1 convolutions on top.
- It runs entirely on GPU.
- It's *learned*, so it generalises to the target dataset rather than being a generic colour/texture heuristic.

---

## 20. Where this lecture lands for the self-driving stack

After this lecture you can wire up:

```
dashcam frame
     │
     ▼
[Faster-R-CNN or YOLO]  ──► list of (class, box, score)
     │            │
     │            └──► [Tracker]  → IDs persist across frames
     │
     ▼
[Segmentor (Lec 12)]   ──► drivable area / lane mask
     │
     ▼
[Sensor fusion + planner]
```

For the build: you start with a **toy Faster-R-CNN equivalent** using torchvision's pretrained model so you can prototype the *interface* (`detector.predict(bgr_image) → list[Detection]`). Real training takes weeks of GPU time — you don't need to train it yourself; you need to *use it correctly* and stitch it into the pipeline.

---

## 21. Connections to prior lectures (the consolidation map)

| Concept (this lecture) | From earlier lecture |
|----------|------|
| CNN backbone for feature extraction | Lec 5-9 (LeNet, AlexNet, VGG, ResNet) |
| Pre-training + fine-tuning | Lec 8 (Transfer learning VGG) |
| Multi-task loss (cls + reg) heads | Lec 5 functional API + Lec 11 dual-head GAN training |
| IoU metric | Lec 12 segmentation |
| RoI Pooling = adaptive pooling | Lec 5/7 max-pool |
| Anchor boxes ~ fixed sliding window grid | Lec 6 augmentation (random crops) |
| Smooth-L1 loss | NEW |
| Selective Search (graph-based segmentation) | Lec 12 (segmentation, but classical) |
| Hard negative mining | NEW concept |
| mAP, AP | NEW |
| NMS | NEW |

---

## 22. The vocabulary you must own after this lecture

Region proposal · Selective Search · IoU · Anchor box · Foreground/background score (objectness) · Region of Interest (RoI) · RoI Pooling · RoI Align · Bounding-box regression · Multi-task loss · Smooth-L1 · Non-Maximum Suppression (NMS) · Soft-NMS · Hard negative mining · Average Precision · mean Average Precision · mAP@0.5 · mAP@[0.5:0.95] · 11-point interpolation · Region Proposal Network (RPN) · Two-stage detector · One-stage detector · Class-specific BB regressor · Class-agnostic NMS · Detection vs. classification vs. localization vs. segmentation · Axis-aligned box · COCO/Pascal/YOLO bbox formats.

If you can't define any of these in one breath, re-read the corresponding section.
