# Lecture 13 — Assignments: Object Detection and R-CNN

> Gate rule: ALL four assignments must be submitted before Lecture 14 opens.
> Each must run end-to-end, produce a measurable number, and write something to `outputs/`.
> Every assignment uses a **different** self-driving use case and mixes concepts from **at least two prior lectures**.

---

## Assignment 1 — REPRODUCE: IoU + NMS from scratch on a *Stalled-vehicle detection* dashcam scene

**Use case:** detect *stalled vehicles in your ego lane* from a parked-traffic dashcam frame. Multiple cars sit close together — perfect to exercise IoU and NMS.

**Connects to:** Lec 12 (IoU was first introduced for segmentation), Lec 5 (your first CNN forward pass).

### What to build (in `build/assignment_01.py`)
1. Implement `iou_xyxy(box_a, box_b)` from scratch in NumPy. Inputs are `(x1, y1, x2, y2)` tuples; output is a float.
2. Implement `iou_matrix(boxes_a, boxes_b)` that returns an `(N, M)` matrix of IoUs.
3. Implement `nms(boxes, scores, iou_threshold=0.5)` from scratch (no `torchvision.ops.nms`).
4. Generate or download a single dashcam frame with at least 4 vehicles in view. Hand-annotate **6 fake predicted boxes** (some overlapping, some unique) with scores. Draw the boxes in red. Run NMS at thresholds {0.3, 0.5, 0.7} and draw the survivors in green.
5. Save three side-by-side comparison images to `outputs/lec13_assignment_01_nms_<thr>.png`.
6. Print: number of boxes before/after at each threshold. **Required numbers** to print and save in `build/DONE.md`:
   - `iou_unit_test_pass: <True/False>` for IoU on the four cases (`disjoint`, `identical`, `containment`, `half-overlap`).
   - `boxes_kept_at_thr_0.3, 0.5, 0.7`.

### Acceptance
- The four IoU unit tests in the script all pass (use `assert`).
- `nms()` returns the same survivor indices as `torchvision.ops.nms` (you may compare for verification but not call it).
- Three output images are saved.

---

## Assignment 2 — MODIFY: Selective Search on a *Traffic-sign-rich* urban scene + Selective-Search-vs-Sliding-Window benchmark

**Use case:** scan a city-intersection dashcam frame for *traffic signs* (small, varied size, often clustered). Compare brute-force sliding window proposals against Selective Search.

**Connects to:** Lec 6 (data augmentation random crops are essentially a window sampler), Lec 10 (multi-scale feature reasoning).

### What to build (in `build/assignment_02.py`)
1. Take any city-intersection image (download or use one from `data/raw/`). Resize to 600x400.
2. Implement a sliding-window proposal generator with **3 scales** (32, 64, 128) and **stride = 16**. Count and record the number of windows.
3. Run OpenCV Selective Search (`cv2.ximgproc.segmentation.createSelectiveSearchSegmentation`, use `switchToSelectiveSearchFast()`). Record the number of proposals and time.
4. Hand-annotate 3 ground-truth boxes around the traffic signs.
5. **Recall@K analysis:** for K in {100, 300, 1000, 2000}, take the top-K proposals from each method (sort sliding windows arbitrarily; SS in default order) and compute fraction of GT boxes with at least one proposal at IoU >= 0.5. Plot recall vs. K for both methods on the same chart.
6. Save plot to `outputs/lec13_assignment_02_recall_vs_proposals.png`.
7. Print/save in DONE.md:
   - `sliding_window_count`, `sliding_window_time_sec`.
   - `selective_search_count`, `selective_search_time_sec`.
   - `recall_at_2000_sliding`, `recall_at_2000_ss`.
   - One sentence: "Selective Search achieved ___ recall in ___ seconds vs sliding window's ___ recall in ___ seconds."

### Acceptance
- Both proposal counts > 0.
- Plot has two distinct curves, axis labels, legend.
- Numbers written in DONE.md match what the script printed (no fudging).

---

## Assignment 3 — PIPELINE: `modules/object_detector.py` — wrap Faster R-CNN as the pipeline's detector for *Pedestrian-on-zebra-crossing* alerts

**Use case:** the most safety-critical detection task in driving — **pedestrians stepping onto a zebra crossing**. We need confident pedestrian boxes from any dashcam frame, fed into the pipeline so a later module can raise a slowdown signal.

**Connects to:** Lec 8 (transfer learning — we use ImageNet-pretrained Faster R-CNN), Lec 12 (the `DrivingSegmentor` interface — we mirror its shape).

### What to build
Create `modules/object_detector.py` containing a class `DashcamObjectDetector` with this interface (this is the contract; do **not** rename methods):

```python
import torch
import numpy as np
import cv2
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)


class DashcamObjectDetector:
    """
    Wraps torchvision's pretrained Faster R-CNN ResNet50-FPN.
    Used by the self-driving pipeline as the 2D detection stage.
    """

    # COCO class indices we care about for driving (full COCO list is 91-long).
    DRIVING_CLASSES = {
        1: 'person',
        2: 'bicycle',
        3: 'car',
        4: 'motorcycle',
        6: 'bus',
        8: 'truck',
        10: 'traffic light',
        13: 'stop sign',
    }
    PALETTE = {
        'person':        (  0, 255,   0),  # green - SAFETY-CRITICAL
        'bicycle':       (255, 165,   0),
        'car':           (  0,   0, 255),
        'motorcycle':    (200, 100, 255),
        'bus':           (255,   0, 255),
        'truck':         (  0, 255, 255),
        'traffic light': (255, 255,   0),
        'stop sign':     (255, 100, 100),
    }

    def __init__(self, score_threshold=0.5, device=None):
        self.score_threshold = score_threshold
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        self.model = fasterrcnn_resnet50_fpn(weights=weights).to(self.device).eval()

    def predict(self, bgr_image):
        """
        Input: BGR uint8 image as (H, W, 3) from cv2.imread.
        Returns: list[dict] with keys 'class', 'box' (x1,y1,x2,y2), 'score'.
        Only returns boxes for DRIVING_CLASSES with score >= self.score_threshold.
        """
        # TODO: convert BGR -> RGB, to tensor (C, H, W), normalise to [0,1], run model
        # TODO: filter by DRIVING_CLASSES and self.score_threshold
        ...

    def visualize(self, bgr_image, detections, thickness=2):
        """Draw boxes + labels + scores on the image. Return annotated BGR copy."""
        ...

    def count_pedestrians_in_lower_half(self, bgr_image):
        """
        Safety helper for the pipeline.
        Returns int = number of persons whose box centre y is in the lower 50% of the image
        (i.e. closer to the ego vehicle).
        """
        ...
```

### In `build/assignment_03.py`
1. Import `DashcamObjectDetector`.
2. Process at least **5 dashcam frames** including at least one with a pedestrian on a crossing.
3. For each frame, save the annotated visualization to `outputs/lec13_assignment_03_frame_<i>.png`.
4. Print per-frame: detection counts by class.
5. **Required numbers** in DONE.md:
   - Total inference time / 5 frames in ms.
   - Total pedestrian count across all frames.
   - Total vehicle count (car + truck + bus + motorcycle) across all frames.
   - `pedestrians_in_lower_half_frame_with_zebra: <int>` — this is the safety-critical number.

### Acceptance
- `modules/object_detector.py` exists and the class has all five methods.
- All 5 frames produce annotated PNGs.
- A pedestrian-crossing frame yields at least one `person` detection.
- Inference time is sensible (< 2 s/frame on CPU, < 200 ms on GPU).

---

## Assignment 4 — RESEARCH: mAP@0.5 and mAP@[0.5:0.95] evaluation harness on a *Lane-change-decision* mini-dataset

**Use case:** to safely change lanes, the AV must know the other lane's vehicle count + positions with high precision. A box that's "roughly right" (IoU 0.5) is not safe enough; we want to measure how the detector behaves under the **stricter** IoU thresholds used by Waymo/KITTI for safety evaluation. Hence: build a real mAP evaluator.

**Connects to:** Lec 12 (per-class IoU/mIoU computation for segmentation — same logic, different surface), Lec 9 (compare backbones: ResNet50 vs MobileNet for inference-cost trade-off).

### What to build (in `build/assignment_04.py`)
1. Construct a **mini detection dataset**: 8 dashcam frames, each with hand-annotated GT boxes for `car` and `person` only. Save GT as a JSON in `data/processed/lec13_mini_eval_gt.json` with schema:
   ```json
   [{"image": "frame_01.jpg",
     "annotations": [{"class": "car", "box": [x1,y1,x2,y2]}, ...]}, ...]
   ```
2. Implement `compute_average_precision(predictions, ground_truths, iou_threshold)` from scratch:
   - sort predictions by confidence,
   - greedily match to unclaimed GTs at the given IoU threshold,
   - compute precision/recall curve,
   - return AP via the 11-point interpolation method.
3. Use your `DashcamObjectDetector` from Assignment 3 to get predictions for all 8 images.
4. Compute and report:
   - `AP_car_at_0.5`, `AP_person_at_0.5`, `mAP_at_0.5`.
   - `mAP@[0.5:0.95]` averaged over IoU thresholds 0.5, 0.55, …, 0.95.
5. **Backbone swap experiment:** also instantiate the model with the `MobileNet_V3_Large_FPN` backbone (`torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn`). Re-score and report mAP again. Compute and report `inference_ms_per_image` for both backbones.
6. **Written defence (~150 words) in DONE.md:** "Which backbone would I deploy on the AV's embedded GPU? Why?" Cover accuracy/latency trade-off using your numbers.
7. Save a PR-curve plot for the `car` class at IoU 0.5 to `outputs/lec13_assignment_04_pr_curve_car.png`.

### Acceptance
- GT JSON exists, has 8 entries.
- AP and mAP values are floats in [0, 1].
- PR-curve plot saved.
- Written defence references your actual numbers, not generic statements.

---

## Submission summary (write to `lectures/lecture_13/DONE.md`)

```
# Lecture 13 DONE

Date: YYYY-MM-DD

## Assignment 1 — IoU + NMS
- iou_unit_test_pass: True/False
- boxes_kept_at_0.3 / 0.5 / 0.7: ___ / ___ / ___

## Assignment 2 — Selective Search benchmark
- sliding_window_count, sliding_window_time_sec: ___, ___
- selective_search_count, selective_search_time_sec: ___, ___
- recall_at_2000_sliding, recall_at_2000_ss: ___, ___

## Assignment 3 — Pipeline detector
- mean_inference_time_ms: ___
- total_pedestrian_count_across_5_frames: ___
- pedestrians_in_lower_half_frame_with_zebra: ___

## Assignment 4 — mAP evaluator
- mAP@0.5: ___
- mAP@[0.5:0.95]: ___
- MobileNet mAP@0.5: ___
- MobileNet inference ms: ___
- backbone choice defended in 150 words below

## What failed / unclear
- 

## Open questions for mentor
- 
```

If any assignment doesn't run, **do not** mark DONE — open an issue with the error and the exact command you ran.
