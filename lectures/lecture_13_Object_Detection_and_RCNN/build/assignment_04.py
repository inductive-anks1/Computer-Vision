"""
Lecture 13 — Assignment 4: RESEARCH / EVAL
mAP@0.5 and mAP@[0.5:0.95] evaluation harness for a lane-change-decision
mini-dataset, plus a ResNet50-vs-MobileNet backbone trade-off study.

Use case: safe lane-change decisions need tight, confident vehicle/person
detections. Hence stricter-than-0.5 IoU evaluation.
Connects to: Lec 12 (per-class IoU/mIoU) + Lec 9 (backbone comparison).

Deliverables (see ASSIGNMENTS.md):
  - data/processed/lec13_mini_eval_gt.json (8 frames, hand-annotated)
  - AP_car_at_0.5, AP_person_at_0.5, mAP@0.5, mAP@[0.5:0.95]
  - same metrics for MobileNet backbone + inference ms/img
  - PR-curve plot for car @ IoU 0.5
  - 150-word written defense in DONE.md
"""

import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import cv2
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from modules.object_detector import DashcamObjectDetector  # noqa: E402

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
GT_JSON = os.path.join("data", "processed", "lec13_mini_eval_gt.json")


# -------------------------------------------------------------------------
# IoU — reuse from Assignment 1
# -------------------------------------------------------------------------
def iou_xyxy(a, b):
    # TODO copy from assignment_01
    raise NotImplementedError


# -------------------------------------------------------------------------
# AP via 11-point interpolation
# -------------------------------------------------------------------------
def compute_ap(predictions, ground_truths, iou_threshold=0.5):
    """
    predictions: list of dicts with 'image', 'box', 'score' for ONE class.
    ground_truths: dict image_id -> list of GT boxes (xyxy) for ONE class.
    Returns: AP (float), precision list, recall list (for plotting).
    """
    # sort predictions by score descending
    preds = sorted(predictions, key=lambda d: -d['score'])
    total_gt = sum(len(v) for v in ground_truths.values())

    if total_gt == 0:
        return 0.0, [], []

    matched = defaultdict(set)
    tp = []
    fp = []

    for p in preds:
        gts = ground_truths.get(p['image'], [])
        best_iou, best_idx = 0.0, -1
        for i, g in enumerate(gts):
            if i in matched[p['image']]:
                continue
            iou = iou_xyxy(p['box'], g)
            if iou > best_iou:
                best_iou, best_idx = iou, i
        if best_iou >= iou_threshold and best_idx >= 0:
            matched[p['image']].add(best_idx)
            tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)

    tp = np.cumsum(tp); fp = np.cumsum(fp)
    recalls = tp / total_gt
    precisions = tp / (tp + fp + 1e-12)

    # 11-point interpolation
    ap = 0.0
    for r in np.linspace(0, 1, 11):
        p_max = precisions[recalls >= r].max() if (recalls >= r).any() else 0.0
        ap += p_max / 11.0
    return ap, precisions.tolist(), recalls.tolist()


# -------------------------------------------------------------------------
# Loaders
# -------------------------------------------------------------------------
def load_gt(json_path):
    with open(json_path) as f:
        records = json.load(f)
    return records  # list[{image, annotations:[{class, box}]}]


def collect_predictions(detector, image_paths):
    """Run detector on each image, return list of predictions keyed by class."""
    per_class = defaultdict(list)
    t0 = time.perf_counter()
    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            continue
        dets = detector.predict(img)
        image_key = os.path.basename(p)
        for d in dets:
            per_class[d['class']].append({
                'image': image_key, 'box': d['box'], 'score': d['score']
            })
    elapsed = time.perf_counter() - t0
    return per_class, elapsed


# -------------------------------------------------------------------------
# Evaluate one backbone
# -------------------------------------------------------------------------
def evaluate(detector, gt_records, label):
    image_paths = [os.path.join("data", "raw", r['image']) for r in gt_records]
    preds_by_class, elapsed = collect_predictions(detector, image_paths)

    # restructure GTs: dict[class] -> dict[image_key] -> [boxes]
    gt_by_class = defaultdict(lambda: defaultdict(list))
    for r in gt_records:
        for a in r['annotations']:
            gt_by_class[a['class']][r['image']].append(a['box'])

    # mAP@0.5
    ap_50 = {}
    pr_curve_car = (None, None)
    for cls in ('car', 'person'):
        ap, P, R = compute_ap(preds_by_class.get(cls, []), gt_by_class.get(cls, {}),
                              iou_threshold=0.5)
        ap_50[cls] = ap
        if cls == 'car':
            pr_curve_car = (P, R)
    mAP_50 = np.mean(list(ap_50.values()))

    # mAP@[0.5:0.95]
    thresholds = np.arange(0.5, 1.0, 0.05)
    maps = []
    for t in thresholds:
        ap_t = []
        for cls in ('car', 'person'):
            ap, _, _ = compute_ap(preds_by_class.get(cls, []),
                                  gt_by_class.get(cls, {}),
                                  iou_threshold=float(t))
            ap_t.append(ap)
        maps.append(np.mean(ap_t))
    mAP_strict = float(np.mean(maps))

    n_imgs = max(len(gt_records), 1)
    print(f"[{label}] AP_car@0.5 = {ap_50['car']:.3f}  "
          f"AP_person@0.5 = {ap_50['person']:.3f}  "
          f"mAP@0.5 = {mAP_50:.3f}  mAP@[0.5:0.95] = {mAP_strict:.3f}  "
          f"({elapsed * 1000 / n_imgs:.1f} ms/img)")

    return {
        'AP_car_0.5': ap_50['car'],
        'AP_person_0.5': ap_50['person'],
        'mAP_0.5': mAP_50,
        'mAP_strict': mAP_strict,
        'inference_ms': elapsed * 1000 / n_imgs,
        'pr_curve_car': pr_curve_car,
    }


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------
def main():
    # TODO step 1: create data/processed/lec13_mini_eval_gt.json with 8 frames
    if not os.path.exists(GT_JSON):
        print(f"GT file missing: {GT_JSON}. Annotate first, then re-run.")
        return

    gt_records = load_gt(GT_JSON)

    # ResNet50 backbone
    resnet_detector = DashcamObjectDetector(score_threshold=0.3)
    resnet_results = evaluate(resnet_detector, gt_records, label="ResNet50-FPN")

    # MobileNet backbone — TODO: extend DashcamObjectDetector with a
    # `backbone='mobilenet'` arg if you haven't yet.
    # mobilenet_detector = DashcamObjectDetector(score_threshold=0.3,
    #                                            backbone='mobilenet')
    # mobilenet_results = evaluate(mobilenet_detector, gt_records, label="MobileNet-FPN")

    # PR curve plot for car @ IoU 0.5 (ResNet)
    P, R = resnet_results['pr_curve_car']
    if P and R:
        plt.figure(figsize=(7, 5))
        plt.plot(R, P, marker='o')
        plt.xlabel('Recall'); plt.ylabel('Precision')
        plt.title('PR curve — car class @ IoU 0.5 (ResNet50)')
        plt.grid(True); plt.ylim(0, 1.05); plt.xlim(0, 1.05)
        plt.savefig(os.path.join(OUTPUT_DIR, "lec13_assignment_04_pr_curve_car.png"),
                    dpi=150, bbox_inches='tight')


if __name__ == "__main__":
    main()
