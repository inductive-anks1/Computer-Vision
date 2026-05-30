"""
Lecture 13 — Assignment 3: PIPELINE INTEGRATION
Wrap a pretrained Faster R-CNN as the pipeline's 2D object detector and
test it on dashcam frames with pedestrians on zebra crossings.

Use case: pedestrian-on-zebra-crossing alerts (safety-critical).
Connects to: Lec 8 (transfer learning — pretrained Faster-RCNN) +
             Lec 12 (the DrivingSegmentor interface we mirror).

This script will:
  1. instantiate modules/object_detector.py::DashcamObjectDetector
  2. run inference on 5+ dashcam frames
  3. save annotated PNGs to outputs/
  4. report safety-critical pedestrian counts

DON'T MODIFY the class interface — see ASSIGNMENTS.md spec.
"""

import os
import sys
import time
import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from modules.object_detector import DashcamObjectDetector  # noqa: E402

OUTPUT_DIR = os.path.join("outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    detector = DashcamObjectDetector(score_threshold=0.5)

    # TODO: provide 5+ frame paths. Include at least one with a pedestrian
    # on a zebra crossing.
    frame_paths = [
        # 'data/raw/dashcam_01_pedestrian_crossing.jpg',
        # 'data/raw/dashcam_02_traffic_jam.jpg',
        # 'data/raw/dashcam_03_highway.jpg',
        # 'data/raw/dashcam_04_intersection.jpg',
        # 'data/raw/dashcam_05_night_urban.jpg',
    ]

    pedestrian_total = 0
    vehicle_total = 0
    crossing_lower_half_count = None
    t0 = time.perf_counter()

    for i, fp in enumerate(frame_paths):
        img = cv2.imread(fp)
        if img is None:
            print(f"[WARN] could not read {fp}")
            continue
        dets = detector.predict(img)

        ped = sum(1 for d in dets if d['class'] == 'person')
        veh = sum(1 for d in dets if d['class'] in ('car', 'truck', 'bus', 'motorcycle'))
        pedestrian_total += ped
        vehicle_total += veh

        # safety helper — only for the crossing scene (frame 0 by convention)
        if i == 0:
            crossing_lower_half_count = detector.count_pedestrians_in_lower_half(img)

        annotated = detector.visualize(img, dets)
        out_path = os.path.join(OUTPUT_DIR, f"lec13_assignment_03_frame_{i:02d}.png")
        cv2.imwrite(out_path, annotated)
        print(f"[frame {i}] {len(dets)} detections | ped={ped} veh={veh} → {out_path}")

    t1 = time.perf_counter()
    n = max(len(frame_paths), 1)
    print(f"Total time {(t1 - t0):.2f} s | mean {(t1 - t0) / n * 1000:.1f} ms/frame")
    print(f"Pedestrian total across {n} frames: {pedestrian_total}")
    print(f"Vehicle    total across {n} frames: {vehicle_total}")
    print(f"Pedestrians in lower half of crossing scene: {crossing_lower_half_count}")


if __name__ == "__main__":
    main()
