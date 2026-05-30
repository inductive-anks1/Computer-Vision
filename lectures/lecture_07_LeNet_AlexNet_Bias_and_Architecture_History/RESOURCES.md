# Lecture 7 — Resources: LeNet, AlexNet, Bias, and Architecture History

---

## The Three Papers Referenced in Lecture

1. **LeCun et al. (1998) — Gradient-Based Learning Applied to Document Recognition (LeNet)**
   - URL: https://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf
   - *Read for:* Section II (Convolutional Neural Networks) and Section III (LeNet-5). Read the architecture description. Skip the graph transformer networks section (Section IV–VI) on first pass.
   - **What to take away:** Understand why weight sharing (the convolution) was a revolutionary idea. Note how they describe the hierarchical feature detector — the exact same language used 25 years later.

2. **Krizhevsky, Sutskever & Hinton (2012) — ImageNet Classification with Deep CNNs (AlexNet)**
   - URL: https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf
   - *Read for:* Section 3 (Architecture — all subsections: ReLU, multi-GPU, LRN, overlapping pooling), Section 4 (Reducing Overfitting — dropout and augmentation).
   - **What to take away:** Read Section 3.3 (Local Response Normalization) carefully — this is tested in interviews. Read Section 4.2 (Dropout) — this is AlexNet's most lasting contribution.

3. **ImageNet — Wikipedia Overview**
   - URL: https://en.wikipedia.org/wiki/ImageNet
   - *Read for:* The "ImageNet Large Scale Visual Recognition Challenge" section and the "Error rates" table. Understand how error rates dropped year by year from 2010 to 2017.
   - **What to take away:** The error rate table tells the entire story of deep learning progress. From 28.2% (2010, no deep learning) to 2.25% (2017, SENet).

---

## Deep Architecture Analysis

4. **"An Intuitive Explanation of Convolutional Neural Networks" — Ujjwal Karn**
   - Covers LeNet and AlexNet with clear diagrams. Best visual reference for understanding how filter counts and spatial dimensions interact.
   - Focus on: the parameter counting section and the "feature map visualization" section — directly connects to Assignment 4.

5. **"A Brief History of CNNs in Image Segmentation: From R-CNN to Mask R-CNN" — Arthur Ouaknine**
   - Gives the architectural lineage from AlexNet through the object detection models you'll build in Lecture 17.
   - Focus on: The intro section showing how each architecture built on the previous one.

---

## GitHub Repos Worth Studying

1. **keras-team/keras-applications**
   - Official Keras implementations of AlexNet (as a reference), VGG16, VGG19, ResNet50 — all the architectures in your timeline.
   - Study: `keras/applications/vgg16.py` — see how a production CNN is structured vs. your tutorial implementations. Note the use of `use_bias=False` before BatchNorm layers.

2. **pytorch/vision (torchvision/models/alexnet.py)**
   - The PyTorch reference implementation of AlexNet. Compare the layer names, sizes, and `AdaptiveAvgPool2d` used instead of hardcoded MaxPool — this is the production version.
   - Even if you don't use PyTorch, reading this file deepens your understanding of what "production implementation" means vs "tutorial implementation."

---

## YouTube Deep-Dives

1. **"AlexNet Architecture Explained" — Yannic Kilcher (YouTube)**
   - 30-minute walkthrough of the AlexNet paper section by section.
   - Focus: Watch the first 20 minutes (up through the Dropout explanation). The last 10 minutes are on historical context — optional but valuable.

2. **CS231n Lecture 9 — CNN Architectures (Stanford)**
   - The canonical academic reference for the architecture timeline.
   - Covers: LeNet → AlexNet → VGGNet → GoogLeNet → ResNet with diagrams and parameter counts.
   - URL: http://cs231n.stanford.edu/slides/2017/cs231n_2017_lecture9.pdf (slides)
