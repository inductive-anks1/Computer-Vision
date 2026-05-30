"""
Lecture 13 — Assignment 2: MODIFY / EXPERIMENT
Selective Search vs Sliding Window on a traffic-sign-rich urban scene.

Use case: scan a city-intersection dashcam frame for traffic signs.
Connects to: Lec 6 (augmentation random crops are essentially window samplers)
             + Lec 10 (multi-scale feature reasoning).

Deliverables (see ASSIGNMENTS.md):
  - sliding_window_count, sliding_window_time_sec
  - selective_search_count, selective_search_time_sec
  - recall@{100, 300, 1000, 2000} for both methods
  - plot saved to outputs/lec13_assignment_02_recall_vs_proposals.png
"""

import os
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -------------------------------------------------------------------------
# IoU (reuse from Assignment 1 — copy or import)
# -------------------------------------------------------------------------
def iou_xyxy(a, b):
    # TODO copy from assignment_01
    raise NotImplementedError


# -------------------------------------------------------------------------
# 1. Sliding-window proposer
# -------------------------------------------------------------------------
def sliding_windows(image, scales=(32, 64, 128), stride=16):
    """Return list of (x1, y1, x2, y2). Multi-scale square windows."""
    H, W = image.shape[:2]
    boxes = []
    for s in scales:
        for y in range(0, H - s + 1, stride):
            for x in range(0, W - s + 1, stride):
                boxes.append((x, y, x + s, y + s))
    return boxes


# -------------------------------------------------------------------------
# 2. Selective Search proposer (OpenCV contrib)
# -------------------------------------------------------------------------
def selective_search(image):
    """Return list of (x1, y1, x2, y2) using OpenCV's fast Selective Search."""
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(image)
    ss.switchToSelectiveSearchFast()
    rects = ss.process()
    return [(x, y, x + w, y + h) for (x, y, w, h) in rects]


# -------------------------------------------------------------------------
# 3. Recall@K computation
# -------------------------------------------------------------------------
def recall_at_k(proposals, gt_boxes, k, iou_threshold=0.5):
    """Fraction of GTs with any of the top-k proposals at IoU >= threshold."""
    subset = proposals[:k]
    hits = 0
    for gt in gt_boxes:
        if any(iou_xyxy(gt, p) >= iou_threshold for p in subset):
            hits += 1
    return hits / len(gt_boxes)


# -------------------------------------------------------------------------
# 4. Run experiment
# -------------------------------------------------------------------------
def main():
    # TODO path to your city-intersection dashcam image
    # image = cv2.imread('path/to/city_intersection.jpg')
    # image = cv2.resize(image, (600, 400))

    # TODO hand-annotate 3 traffic-sign GTs (x1, y1, x2, y2)
    gt_boxes = [
        # (x1, y1, x2, y2),
    ]

    # ----- Sliding window -----
    t0 = time.perf_counter()
    # sw_boxes = sliding_windows(image, scales=(32, 64, 128), stride=16)
    sw_time = time.perf_counter() - t0
    # print(f"[Sliding] {len(sw_boxes)} windows in {sw_time:.3f} s")

    # ----- Selective Search -----
    t0 = time.perf_counter()
    # ss_boxes = selective_search(image)
    ss_time = time.perf_counter() - t0
    # print(f"[SS] {len(ss_boxes)} proposals in {ss_time:.3f} s")

    # ----- Recall curves -----
    Ks = [100, 300, 1000, 2000]
    # sw_recalls = [recall_at_k(sw_boxes, gt_boxes, k) for k in Ks]
    # ss_recalls = [recall_at_k(ss_boxes, gt_boxes, k) for k in Ks]

    plt.figure(figsize=(8, 5))
    # plt.plot(Ks, sw_recalls, marker='o', label='Sliding window')
    # plt.plot(Ks, ss_recalls, marker='s', label='Selective Search')
    plt.xlabel("Top-K proposals")
    plt.ylabel("Recall @ IoU 0.5")
    plt.title("Recall vs. number of proposals — traffic-sign detection scene")
    plt.legend(); plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "lec13_assignment_02_recall_vs_proposals.png"),
                dpi=150, bbox_inches='tight')


if __name__ == "__main__":
    main()
