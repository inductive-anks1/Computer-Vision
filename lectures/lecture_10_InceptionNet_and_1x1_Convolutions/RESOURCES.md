# Lecture 10 — Resources: InceptionNet (GoogLeNet) and 1×1 Convolutions

---

## The Papers

1. **Szegedy et al. (2014) — Going Deeper with Convolutions (GoogLeNet / Inception V1)**
   - URL: https://arxiv.org/abs/1409.4842
   - The original paper. Read in this order:
     - **Section 3 (Motivation):** Why width over depth. The Hebbian principle (read this paragraph 3 times).
     - **Section 4 (Architectural Details):** The Inception module, including Figure 2 (the naive vs final design comparison).
     - **Section 5 (GoogLeNet):** Table 1 lists every filter count of every module. Match it against the class notebook.
   - **What to take away:** Section 4's explanation of how 1×1 convs reduce computation. This is the single most important idea in the paper.

2. **Lin, Chen, Yan (2013) — Network In Network**
   - URL: https://arxiv.org/abs/1312.4400
   - The paper that introduced the 1×1 convolution concept. GoogLeNet credits this as the direct inspiration for the Inception module.
   - **What to take away:** Section 2 — how 1×1 convs serve as a per-pixel MLP. This is the theoretical basis for InceptionNet.

3. **Szegedy et al. (2015) — Rethinking the Inception Architecture (Inception V2/V3)**
   - URL: https://arxiv.org/abs/1512.00567
   - Follow-up paper. Two key improvements: (1) factorize 5×5 into two 3×3 convs (cheaper), (2) factorize 3×3 into 1×3 + 3×1 (even cheaper). Inception V3 is the version most commonly used today.
   - **What to take away:** Section 3 (Factorizing Convolutions). The trick of using 1×N + N×1 to replace N×N is everywhere in modern architectures.

4. **Szegedy et al. (2016) — Inception-v4, Inception-ResNet and the Impact of Residual Connections**
   - URL: https://arxiv.org/abs/1602.07261
   - The paper that combines Inception (width) with ResNet (skip connections). The convergence of the two ideas.

---

## High-Quality Blogs and Tutorials

1. **"A Simple Guide to the Versions of the Inception Network" — Bharath Raj (Towards Data Science)**
   - Walks through Inception V1 → V2 → V3 → V4 with diagrams. Best single resource if you only have 20 minutes.
   - Focus on: the V1 → V2 transition (factorizing convs).

2. **"GoogLeNet Architecture Explained" — Paperspace Blog**
   - Detailed walkthrough of the GoogLeNet architecture with annotated diagrams of each Inception module.
   - Focus on: the table mapping filter counts to module names (3a, 3b, 4a, etc.). Match this to the class notebook.

3. **"1x1 Convolutions: Understanding the Most Useful Convolutional Layer" — Aman Agarwal**
   - Deep dive into 1×1 convs from three angles: dimensionality reduction, channel mixing, and cross-channel feature pooling.
   - Required reading if you want to deeply understand why Inception works.

---

## GitHub Repos

1. **keras-team/keras-applications (keras/applications/inception_v3.py)**
   - Production implementation of Inception V3. Study how the Inception modules are organized into stages.
   - Compare against the class notebook's V1 implementation — V3 uses factorized convs.

2. **tensorflow/models (research/slim/nets/inception_v1.py)**
   - The TF-Slim implementation of the original GoogLeNet. Closest to the paper.

---

## YouTube

**"GoogLeNet / Inception Module Explained" — Aladdin Persson (YouTube)**
- 25-minute walkthrough with code. He implements the Inception module from scratch and builds GoogLeNet step by step.
- Watch in full — every minute is useful for this lecture.

**"1x1 Convolutions" — Andrew Ng (Coursera CNN course, free preview)**
- 5-minute clip explaining 1×1 convs intuitively. Andrew Ng calls it the "Network In Network" trick.

---

## Tools

**Netron — Architecture Visualizer**
- URL: https://netron.app
- Load `keras.applications.InceptionV3()` and save it, then drag the file into Netron. You'll see the parallel branches visually — this clicks the multi-path idea into place.
