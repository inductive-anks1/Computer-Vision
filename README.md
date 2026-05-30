# Deep Learning for Computer Vision — Self-Driving Car Perception Pipeline

CampusX DLCV course project. Every lecture builds one module toward a real autonomous driving perception system.

## Final Deliverable

`pipeline.py` — takes a video file, outputs annotated frames with object detections, road segmentation, and scene classification.

```
python pipeline.py --input data/raw/sample_video.mp4
```

## Module Map

| Module | File | Lectures | What It Does |
|--------|------|---------|-------------|
| M0 | `modules/data_loader.py` | 1-2 | Load, normalize, visualize driving images |
| M1 | `modules/feature_extractor.py` | 3-5 | Hand-coded convolution, edge detection |
| M2 | `modules/backbone_v1.py` | 6-8 | Custom CNN: road/not-road classifier |
| M3 | `modules/lenet_classifier.py` | 9-10 | LeNet-5 implementation |
| M4 | `modules/augmentation.py` | 11 | Driving-condition augmentation pipeline |
| M5 | `modules/backbone_v2.py` | 12-15 | AlexNet / VGG / ResNet comparison; best winner |
| M6 | `modules/backbone_v3.py` | 16 | Transfer learning with MobileNetV2 |
| M7 | `modules/object_detector.py` | 17 | YOLOv8 wrapper: cars, people, signs |
| M8 | `modules/segmentor.py` | 18 | DeepLabV3 road segmentation |
| M9 | `modules/synthetic_data_gen.py` | 19 | GAN-based night image synthesis |
| — | `modules/visualizer.py` | — | Overlay detections + segmentation on frames |

## How This Project Works

No lecture is complete until working code with a measurable output exists. See `PROGRESS.md` for the tracker.

Each lecture lives in `lectures/lecture_NN/` and contains:
- `PRE.md` — written before watching (predictions)
- `NOTES.md` — structured notes during the lecture
- `build/solution.py` — the working code deliverable
- `DONE.md` — completion log with the metric achieved
