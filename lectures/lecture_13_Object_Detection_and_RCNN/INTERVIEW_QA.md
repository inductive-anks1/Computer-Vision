# Lecture 13 — Interview Questions: Object Detection and R-CNN

## Foundational (asked at all levels)

**1. Q:** Explain the difference between classification, localization, and detection.
**A:** Classification predicts one label for the whole image (no location). Localization predicts one label + one bounding box, assuming exactly one object. Detection predicts a *variable* number of (label, box, confidence) tuples — the model doesn't know in advance how many objects exist or where. Detection is harder because the output size is dynamic, which standard CNNs (fixed output) cannot produce directly.

**2. Q:** What is Intersection over Union (IoU)? What are its properties?
**A:** `IoU(A, B) = Area(A ∩ B) / Area(A ∪ B)`. It's a measure of overlap normalised to [0, 1]: 0 = disjoint, 1 = identical. Symmetric. Scale-invariant. Used everywhere in detection: labelling proposals/anchors, NMS, and as the matching criterion in mAP. Most common threshold is 0.5 (a TP requires IoU ≥ 0.5 to the GT).

**3. Q:** Why does the naive sliding-window approach not scale for object detection?
**A:** Combinatorial explosion. For an H×W image you must try every position × every scale × every aspect ratio of window. Even with stride > 1 and limited scales, you end up with tens of millions of CNN forward passes per image. R-CNN reduces this to ~2000 candidate boxes (via Selective Search) and Faster R-CNN reduces it further to a fixed small set learned by the RPN.

**4. Q:** What are the three modules of R-CNN?
**A:** (1) Region proposer — Selective Search produces ~2000 class-agnostic candidate boxes. (2) CNN feature extractor — a fine-tuned AlexNet/VGG produces a 4096-d vector per warped region. (3) A set of class-specific linear SVMs (one binary classifier per class) plus a class-specific bounding-box regressor.

**5. Q:** How are bounding boxes commonly represented and why does the representation matter?
**A:** Common formats: Pascal VOC `(x1, y1, x2, y2)`, COCO `(x_tl, y_tl, w, h)`, YOLO `(x_c, y_c, w, h)` normalised to [0,1] by image size. Representation matters because (a) you must convert when mixing libraries, (b) normalised coordinates are resize-invariant which YOLO needs for multi-resolution input, and (c) center-form makes bounding-box regression formulas cleaner (translation normalised by box size, log-scale on width/height).

## Intermediate (2-3 YOE level)

**6. Q:** What is Non-Maximum Suppression (NMS)? Why is it necessary?
**A:** Detectors output many overlapping boxes for the same object. NMS keeps the highest-confidence box and removes others that overlap it heavily (IoU above some threshold, typically 0.5). Algorithm: sort by score → take the top one → drop others with IoU > threshold → repeat until empty. Run **per class** in R-CNN (a car box and a pedestrian box can coexist even if they overlap). Without NMS, your output would be cluttered duplicates.

**7. Q:** Explain Selective Search at a high level.
**A:** It's a classical graph-based region proposer (not learned). It over-segments the image into hundreds of tiny regions, then greedily merges adjacent regions based on similarity (colour histogram, texture, size, shape compatibility). Every intermediate region during merging becomes a candidate box. Produces ~2000 proposals per image with ~98% recall. Output is class-agnostic — Selective Search has no idea what's in a box.

**8. Q:** Why does R-CNN use SVMs instead of just using the CNN's softmax?
**A:** Three reasons from the paper's ablation: (1) SVMs are trained with stricter positive/negative labelling (positive = GT box, negative = IoU ≤ 0.3) vs. the softmax fine-tuning's looser IoU ≥ 0.5 threshold, giving cleaner data. (2) Hard negative mining is integrated into SVM training but not the softmax pass. (3) Historical inertia — SVMs were the standard binary classifier in 2014. Fast R-CNN drops them and uses a softmax + smooth-L1 multi-task head; that approach won.

**9. Q:** How does R-CNN's bounding-box regression work mathematically?
**A:** Given proposal `P = (P_x, P_y, P_w, P_h)` and GT `G = (G_x, G_y, G_w, G_h)` in center-form, the regressor predicts 4 numbers `(t_x, t_y, t_w, t_h)` where `t_x = (G_x − P_x)/P_w`, `t_y = (G_y − P_y)/P_h`, `t_w = log(G_w/P_w)`, `t_h = log(G_h/P_h)`. Translation is normalised by proposal size (scale invariance); width/height in log space ensures positive recovered values. There is one linear regressor per class. Only proposals with IoU ≥ 0.6 to a GT are used for training (linear correction can't fix a far-off proposal).

**10. Q:** Define mAP and walk through how it's computed.
**A:** For one class: sort predictions by confidence; walk down the list computing precision and recall *up to that point* (a prediction is TP if its IoU to an unmatched GT ≥ 0.5, FP otherwise); plot precision vs. recall; AP = area under the PR curve (often approximated as the average precision at 11 recall levels). mAP = mean of APs across all classes. mAP@0.5 uses IoU threshold 0.5; mAP@[0.5:0.95] averages mAP over 10 IoU thresholds 0.50–0.95 (the COCO standard, which rewards tight boxes).

**11. Q:** How is each region proposal labelled during R-CNN's CNN fine-tuning?
**A:** If the proposal has IoU ≥ 0.5 with any GT box, label it with that GT box's class. Else label it as background. Sample 32 positives + 96 background per mini-batch (1:3 ratio) to combat the heavy class imbalance (most proposals are background).

**12. Q:** Why do R-CNN's BB regressors only train on proposals with IoU ≥ 0.6?
**A:** The regressor is a *linear* model assuming the proposal is already close to the GT. For an IoU 0.2 proposal — the box is barely on the object — no linear shift can recover GT; the targets `t_x, t_y, t_w, t_h` would be huge and noisy. Filtering to IoU ≥ 0.6 keeps the regression problem in the linear regime.

**13. Q:** What are the four limitations of R-CNN?
**A:** (1) Three-stage training (CNN fine-tune → SVM training → regressor training) — brittle and slow. (2) Hundreds of GB disk because features for every proposal of every image are stored. (3) ~47 s per image at inference because the CNN runs once per proposal (2000 forwards). (4) Selective Search is fixed/not learned — if it misses an object, the rest of the system has no recourse.

**14. Q:** What changes did Fast R-CNN introduce, and what did it solve?
**A:** (a) Run the CNN once over the whole image (not 2000 times); share the conv feature map across proposals. (b) RoI Pooling — pool any-sized RoI down to a fixed 7×7 grid so FC layers accept it. (c) Single multi-task head: softmax for class + smooth-L1 for box regression, jointly trained with the conv backbone. This collapsed training into one stage, cut inference to ~1.8 s/image, and eliminated SVMs.

**15. Q:** What is RoI Pooling? What problem does it have, and how was it fixed?
**A:** Given a variable-sized RoI in the conv feature map, RoI Pooling divides it into a fixed grid (e.g. 7×7), max-pools inside each cell, and outputs a fixed-size feature. Problem: it quantises the RoI to integer feature-map cells. For a 16x-downsampled feature map, a 1-cell rounding error = 16-pixel image-space error, which hurts small objects (distant traffic signs). Fixed by **RoI Align** (Mask R-CNN, 2017), which uses bilinear interpolation instead of rounding.

## Advanced / Tricky

**16. Q:** What is the smooth-L1 loss and why is it preferred over MSE for bounding-box regression?
**A:** `smooth_L1(x) = 0.5x² if |x| < 1, else |x| − 0.5`. It is quadratic near zero (gradient proportional to error → smooth fine-tuning) and linear far from zero (gradient bounded → robust to outliers and exploding gradients). MSE alone explodes on outlier deltas (predicted box very far from GT); pure L1 has a non-smooth gradient at zero. Smooth-L1 gets the best of both, which matters because real BB deltas often have outliers from bad proposals.

**17. Q:** Explain anchor boxes in Faster R-CNN. Why 9 per location?
**A:** Anchor boxes are pre-defined reference boxes centred at each spatial location of the feature map. The RPN doesn't predict free-form boxes; it predicts deltas `(t_x, t_y, t_w, t_h)` from each anchor. Standard: 3 scales (e.g. 128, 256, 512 in image pixels) × 3 aspect ratios (1:1, 1:2, 2:1) = 9 anchors per location. This covers the typical range of object sizes/shapes in natural images while keeping the prediction count tractable. On a 60×40 feature map → 21,600 anchors, of which only ~300 survive the RPN's confidence threshold + NMS.

**18. Q:** How are anchors labelled for RPN training?
**A:** Positive if IoU ≥ 0.7 with any GT **OR** if it's the anchor with the highest IoU for some GT (this OR-clause guarantees every GT object has at least one positive). Negative if IoU ≤ 0.3 with ALL GTs. Anchors in between are ignored during loss. Sample ~256 anchors per image, 1:1 positive:negative if possible, otherwise pad with negatives.

**19. Q:** What is class-specific vs. class-agnostic NMS, and when would you use each?
**A:** Class-specific NMS runs the algorithm independently per class. A car detection and an overlapping pedestrian detection both survive (different classes). Class-agnostic NMS sees all detections regardless of class and drops any with high overlap. Used when class scores are very reliable (modern one-stage detectors) or when you want to enforce the rule that any pixel belongs to at most one object (instance segmentation post-processing). R-CNN, Fast R-CNN, and Faster R-CNN all use class-specific by default.

**20. Q:** How does Faster R-CNN train the shared backbone and the RPN together?
**A:** The original paper uses a **4-step alternating training** to avoid both gradients fighting: (1) train RPN end-to-end on ImageNet-pretrained backbone; (2) train Fast R-CNN head on RPN proposals; (3) freeze conv layers and re-train RPN; (4) freeze conv layers and re-train Fast R-CNN head. Modern implementations just do joint end-to-end training with one combined loss (`L_rpn + L_detection`), which works fine once you get the initialisation right.

## Common Misconceptions

**21. Q:** A candidate said "Selective Search outputs class labels for each region." What's wrong?
**A:** Selective Search is purely a *region proposer* — it tells you "this rectangle is likely interesting" based on hand-engineered colour/texture/size signals. It outputs only boxes, never classes. Class scoring happens downstream in the CNN + SVM stage of R-CNN. Confusing the two means missing why R-CNN needs the second stage at all.

**22. Q:** Why is mAP@0.5 not enough for safety-critical applications like AV?
**A:** mAP@0.5 only requires IoU ≥ 0.5 — a predicted car box that covers half of the actual car still counts as TP. In driving, an under-sized box could miss the car's actual extent (its bumper reaches further than the box), causing the planner to under-estimate occupied space and steer into it. COCO-style mAP@[0.5:0.95] forces tighter boxes by averaging over IoU thresholds up to 0.95, which is closer to what AV teams care about. Waymo's evaluation goes further by per-distance-bucket AP since far-away objects matter differently from close ones.

**23. Q:** Why does R-CNN warp every proposal to 227×227 even though that distorts the object?
**A:** Because the CNN backbone (AlexNet) has a fixed input size; FC layers downstream require fixed flattened dimensions. Anisotropic warp (independent x/y scaling) plus context padding (~16 px around the proposal) was the empirical winner in the R-CNN ablation — slightly better than isotropic resize-and-pad. The distortion is tolerable because the CNN is fine-tuned on warped crops too, so it learns to handle distorted inputs. Modern detectors avoid this by using RoI Pool/Align, which sidesteps the fixed-input-size constraint.
