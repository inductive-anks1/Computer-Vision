"""
Lecture 13 — Assignment 1: REPRODUCE
IoU + NMS from scratch on a stalled-vehicle dashcam scene.

Use case: stalled vehicles in your ego lane (cluttered, overlapping boxes).
Connects to: Lec 12 (IoU for segmentation) + Lec 5 (CNN forward pass).

Deliverables (see ASSIGNMENTS.md for full spec):
  - working iou_xyxy, iou_matrix, nms
  - 4 IoU unit-tests pass (asserts in this file)
  - 3 NMS comparison images at thresholds 0.3 / 0.5 / 0.7
  - numbers logged to lectures/lecture_13/build/DONE.md
"""

import os
import numpy as np
import cv2

OUTPUT_DIR = os.path.join("outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -------------------------------------------------------------------------
# 1. IoU from scratch
# -------------------------------------------------------------------------
def iou_xyxy(box_a, box_b):
    """
    box_a, box_b: (x1, y1, x2, y2) in pixels, x2 > x1 and y2 > y1.
    Returns IoU as a float in [0, 1].
    """
    # TODO implement
    raise NotImplementedError


def iou_matrix(boxes_a, boxes_b):
    """
    boxes_a: array (N, 4), boxes_b: array (M, 4).
    Returns: array (N, M) of IoUs.
    Vectorise with NumPy broadcasting — no python loop over both N and M.
    """
    # TODO implement
    raise NotImplementedError


# -------------------------------------------------------------------------
# 2. NMS from scratch
# -------------------------------------------------------------------------
def nms(boxes, scores, iou_threshold=0.5):
    """
    boxes: (N, 4) xyxy, scores: (N,) float.
    Returns: indices of boxes to keep, in descending score order.
    Do not call torchvision.ops.nms or cv2.dnn.NMSBoxes.
    """
    # TODO implement
    raise NotImplementedError


# -------------------------------------------------------------------------
# 3. Hand-annotated stalled-vehicle scene
# -------------------------------------------------------------------------
# TODO: load a dashcam frame with >=4 stalled/parked vehicles into `image` (BGR).
# TODO: create 6 fake predicted boxes covering them with overlaps + a couple of FPs.
# Format: (class_id, x1, y1, x2, y2, score)

predictions = [
    # (cls, x1, y1, x2, y2, score)  ← fill in by hand for your image
    # e.g. (0, 120, 200, 320, 380, 0.92),
]


def draw_boxes(img, boxes, color, labels=None, thickness=2):
    out = img.copy()
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in b[:4]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        if labels is not None:
            cv2.putText(out, str(labels[i]), (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


# -------------------------------------------------------------------------
# 4. Required unit tests for iou_xyxy
# -------------------------------------------------------------------------
def run_iou_unit_tests():
    """Returns True only if all four cases pass."""
    a = (0, 0, 10, 10)
    b_disjoint = (20, 20, 30, 30)
    b_identical = (0, 0, 10, 10)
    b_contained = (2, 2, 8, 8)      # inside a → IoU = 36/100 = 0.36
    b_half = (5, 0, 15, 10)         # half-overlap → IoU = 50/150 ≈ 0.333

    assert abs(iou_xyxy(a, b_disjoint) - 0.0) < 1e-6, "disjoint failed"
    assert abs(iou_xyxy(a, b_identical) - 1.0) < 1e-6, "identical failed"
    assert abs(iou_xyxy(a, b_contained) - 0.36) < 1e-6, "containment failed"
    assert abs(iou_xyxy(a, b_half) - (50.0 / 150.0)) < 1e-6, "half-overlap failed"
    return True


# -------------------------------------------------------------------------
# 5. Run the experiment
# -------------------------------------------------------------------------
def main():
    pass_iou = run_iou_unit_tests()
    print(f"[1] IoU unit tests pass: {pass_iou}")

    # TODO image = cv2.imread('path/to/stalled_vehicles.jpg')
    # TODO boxes_xyxy = np.array([p[1:5] for p in predictions], dtype=float)
    # TODO scores    = np.array([p[5]   for p in predictions], dtype=float)

    # for thr in (0.3, 0.5, 0.7):
    #     keep = nms(boxes_xyxy, scores, iou_threshold=thr)
    #     print(f"[2] NMS thr={thr}: kept {len(keep)} of {len(boxes_xyxy)}")
    #     left  = draw_boxes(image, boxes_xyxy, color=(0, 0, 255))
    #     right = draw_boxes(image, boxes_xyxy[keep], color=(0, 255, 0))
    #     panel = np.hstack([left, right])
    #     cv2.imwrite(os.path.join(OUTPUT_DIR, f"lec13_assignment_01_nms_{thr}.png"), panel)


if __name__ == "__main__":
    main()
