# Lecture 13 — Resources: Object Detection and R-CNN

## Landmark Papers (read in this order)

1. **Girshick, Donahue, Darrell, Malik (2014)** — "Rich feature hierarchies for accurate object detection and semantic segmentation"
   - arXiv: https://arxiv.org/abs/1311.2524
   - **Read for:** sections 2 (architecture), 3 (training pipeline including SVMs and BB regression). Skim section 5 (results).
   - The original R-CNN paper. The appendix on bounding-box regression (Appendix C) is what the slide formula `G_x = P_w·t_x + P_x` comes from — read it.

2. **Uijlings, van de Sande, Gevers, Smeulders (2013)** — "Selective Search for Object Recognition"
   - http://www.huppelen.nl/publications/selectiveSearchDraft.pdf
   - **Read for:** sections 3.1–3.3 — the four similarity measures. Don't try to implement; understand only.

3. **Girshick (2015)** — "Fast R-CNN"
   - arXiv: https://arxiv.org/abs/1504.08083
   - **Read for:** section 2 (RoI Pooling), section 3 (multi-task loss). This paper kills SVMs and shows joint training.

4. **Ren, He, Girshick, Sun (2015)** — "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks"
   - arXiv: https://arxiv.org/abs/1506.01497
   - **Read for:** the RPN (section 3.1), anchor boxes (section 3.1.1), 4-step alternating training (section 3.2).

5. **He, Gkioxari, Dollár, Girshick (2017)** — "Mask R-CNN"
   - arXiv: https://arxiv.org/abs/1703.06870
   - **Read for:** RoI Align (section 3, "RoIAlign"). It fixes the quantisation flaw of RoI Pooling that the slides flagged.

## Tutorials / Blog Posts

1. **Lilian Weng — Object Detection for Dummies**
   - https://lilianweng.github.io/posts/2017-12-31-object-recognition-part-3/
   - Walks through R-CNN → Fast R-CNN → Faster R-CNN with crisp diagrams. Best one-stop blog read.

2. **Jonathan Hui — Understanding Faster R-CNN**
   - https://jonathan-hui.medium.com/faster-r-cnn-3a3edec0a01b
   - The anchor-box section is the clearest visual explanation available.

3. **Distill / Stanford CS231n — Detection lecture notes**
   - https://cs231n.github.io/  (Lecture 11 Detection)
   - The mAP worked example with the dog/cat table is from these notes.

4. **PyImageSearch — Selective Search with OpenCV**
   - https://pyimagesearch.com/2020/06/29/opencv-selective-search-for-object-detection/
   - Practical guide. Useful because the assignment uses `cv2.ximgproc.segmentation.createSelectiveSearchSegmentation`.

5. **Roboflow — mAP Explained**
   - https://blog.roboflow.com/mean-average-precision/
   - Visual walkthrough of mAP@0.5 vs mAP@[0.5:0.95]. Read before working on the eval assignment.

## GitHub Repos Worth Reading

1. **rbgirshick/rcnn** (original R-CNN) — https://github.com/rbgirshick/rcnn
   - MATLAB. Read the README and the proposal/SVM scripts to feel how staged the training was.

2. **rbgirshick/fast-rcnn** — https://github.com/rbgirshick/fast-rcnn
   - Python + Caffe. The first end-to-end trainable detector.

3. **torchvision references / detection** — https://github.com/pytorch/vision/tree/main/references/detection
   - Modern, clean PyTorch training loop for Faster R-CNN + Mask R-CNN on COCO. Read `engine.py` and `coco_eval.py`.

4. **facebookresearch/detectron2** — https://github.com/facebookresearch/detectron2
   - Industrial-strength implementation. Browse `detectron2/modeling/roi_heads/`. You will not write code at this level; you should understand it.

## YouTube Deep Dives

1. **Stanford CS231n 2017 Lecture 11 — Detection and Segmentation** (Fei-Fei Li / Justin Johnson)
   - The R-CNN → Fast → Faster timeline explained with the original speed/accuracy plots.
2. **Aladdin Persson — Faster R-CNN paper walk-through**
   - Line-by-line through the loss and the anchor labelling rules.
3. **Yannic Kilcher — Mask R-CNN**
   - 25-minute paper read with great intuition about why RoI Align matters.

## Driving-specific reading (optional but high-value)

1. **KITTI Object Detection benchmark** — https://www.cvlibs.net/datasets/kitti/eval_object.php
   - Standard benchmark for car/pedestrian/cyclist detection. mAP definitions are different from COCO; read their `devkit_object.zip` README.
2. **BDD100K dataset paper** (Yu et al., 2018) — https://arxiv.org/abs/1805.04687
   - 100k driving videos with 2D detection labels for 10 classes. Used by most modern AV-detection benchmarks.
3. **Waymo Open Dataset paper** (Sun et al., 2020) — https://arxiv.org/abs/1912.04838
   - 2D and 3D detection. The 2D detection track uses mAP@[0.5:0.95]; numbers there give a realistic sense of state-of-the-art.

## Cheat-sheet links

- IoU formula derivation: https://pyimagesearch.com/2016/11/07/intersection-over-union-iou-for-object-detection/
- NMS reference implementation (PyTorch): `torchvision.ops.nms`
- Anchor box generator (PyTorch): `torchvision.models.detection.anchor_utils.AnchorGenerator`
- mAP toolbox: `pycocotools.cocoeval.COCOeval` — the de-facto standard scorer.
