# Lecture 12 — Resources: U-Net, Image Segmentation, and Encoder-Decoder Architectures

---

## The Papers

1. **Ronneberger, Fischer, Brox (2015) — U-Net: Convolutional Networks for Biomedical Image Segmentation**
   - URL: https://arxiv.org/abs/1505.04597
   - The U-Net paper. Read in this order:
     - **Section 1 (Introduction):** Motivation — biomedical image segmentation, small datasets, the need to preserve spatial information
     - **Section 2 (Network Architecture):** The contracting + expansive path design, copy and crop, overlap-tile strategy
     - **Section 3 (Training):** Weighted cross-entropy for imbalanced foreground
     - **Section 4 (Experiments):** Performance on EM segmentation challenges
   - **What to take away:** The architectural diagram (Figure 1) — memorize it. The skip connection idea. The concept of an asymmetric output (388×388 from 572×572 input due to valid padding).

2. **Long, Shelhamer, Darrell (2015) — Fully Convolutional Networks for Semantic Segmentation (FCN)**
   - URL: https://arxiv.org/abs/1411.4038
   - The paper that came BEFORE U-Net and introduced the encoder-decoder idea for segmentation. Less elegant than U-Net but historically important.
   - **What to take away:** Section 3.3 (Combining what and where). FCN takes a pre-trained classification CNN (VGG-16), removes the FC layers, and adds upsampling. This is the foundation that U-Net refined.

3. **Chen et al. (2017) — Rethinking Atrous Convolution for Semantic Image Segmentation (DeepLabV3)**
   - URL: https://arxiv.org/abs/1706.05587
   - The other dominant segmentation architecture. Uses atrous (dilated) convolutions instead of pooling to preserve resolution. Most production self-driving stacks use DeepLab variants.
   - **What to take away:** Section 4 (Atrous Spatial Pyramid Pooling) — captures multi-scale context without losing resolution.

---

## Supporting Reading

4. **He et al. (2017) — Mask R-CNN**
   - URL: https://arxiv.org/abs/1703.06870
   - Extends Faster R-CNN with a segmentation head. Does **instance segmentation** — distinguishes individual instances of the same class (each pedestrian gets its own mask, not just "pedestrian" pixels).
   - **What to take away:** The difference between SEMANTIC and INSTANCE segmentation. Self-driving needs both depending on the task.

5. **Milletari, Navab, Ahmadi (2016) — V-Net (Dice loss paper)**
   - URL: https://arxiv.org/abs/1606.04797
   - Where the Dice loss comes from. Essential reading if you'll train on class-imbalanced segmentation data.

---

## High-Quality Blogs and Tutorials

1. **"U-Net Explained" — Towards Data Science (Heet Sankesara)**
   - Walks through the U-Net architecture with diagrams and code. Best single resource for understanding the architecture.

2. **"A 2021 guide to Semantic Segmentation" — Nanonets blog**
   - Compares U-Net, FCN, DeepLab, SegNet side by side. Includes the modern architectures you'll see in production.

3. **Keras "Image segmentation with a U-Net-like architecture" tutorial**
   - URL: https://keras.io/examples/vision/oxford_pets_image_segmentation/
   - Official tutorial. Trains a U-Net on Oxford Pets dataset. Production-quality code.

4. **PyImageSearch "Semantic Segmentation with PyTorch + U-Net"**
   - Comprehensive end-to-end implementation. Good if you want to compare PyTorch vs Keras implementations.

---

## GitHub Repos Worth Studying

1. **zhixuhao/unet (Keras implementation)**
   - The reference Keras implementation of U-Net for medical imaging. The original "go-to" repo when starting with U-Net.

2. **bmsookim/U-Net-Pytorch**
   - Clean PyTorch implementation. Good for studying how each layer is wired.

3. **segmentation_models (qubvel/segmentation_models)**
   - Production-grade library with 4 architectures × 11 backbones. Use this when you need a real segmentation model in 3 lines.

4. **tensorflow/models — DeepLab repository**
   - The official DeepLab implementation. The architecture used in many self-driving stacks.

---

## YouTube

1. **"U-Net Image Segmentation in Keras — Tutorial" — Aladdin Persson**
   - 1-hour deep walkthrough with code. Implements U-Net from scratch on a real dataset.

2. **"Semantic Segmentation — Stanford CS231n"**
   - URL: http://cs231n.stanford.edu/slides/2017/cs231n_2017_lecture11.pdf
   - The canonical academic introduction to segmentation. Covers FCN, U-Net, and SegNet in 60 minutes.

---

## Datasets for Self-Driving Segmentation Practice

- **Cityscapes:** https://www.cityscapes-dataset.com/ — 5K finely annotated urban scenes, 30 classes
- **KITTI Semantic:** http://www.cvlibs.net/datasets/kitti/eval_semantics.php — 200 train + 200 test images
- **BDD100K:** https://bdd-data.berkeley.edu/ — 100K dashcam videos with segmentation
- **CamVid:** http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/ — 32 classes, 700+ images, dashcam style

---

## Tools

**Labelme / CVAT — Manual Annotation Tools**
- For creating your own segmentation masks (polygon annotation → per-pixel masks).
- Labelme: https://github.com/wkentaro/labelme
- CVAT: https://github.com/openvinotoolkit/cvat (the industry standard)

**Netron**
- Drag your trained U-Net .h5 into https://netron.app/ to see the U-shape visually. Confirms your understanding of the skip connections.
