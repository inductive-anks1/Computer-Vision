# Lecture 8 — Resources: VGG16, VGG19, and Transfer Learning

---

## Primary Papers

1. **Simonyan & Zisserman (2014) — Very Deep Convolutional Networks for Large-Scale Image Recognition (VGGNet)**
   - URL: https://arxiv.org/abs/1409.1556
   - *Read for:* Section 2 (ConvNet Configurations — Table 1 showing all VGG variants A/B/D/E), Section 3 (Classification Framework — training details), Section 4.1 (Single Scale Evaluation table).
   - **What to take away:** Table 1 is the entire VGG story — read every column. Notice how they ablated depth systematically (A=11 layers, B=13, D=16=VGG16, E=19=VGG19). Each row proves that adding one more conv layer helps. The argument for 3×3 kernels is in Section 2.1.

2. **Yosinski et al. (2014) — How Transferable Are Features in Deep Neural Networks?**
   - URL: https://arxiv.org/abs/1411.1792
   - *Read for:* The full paper is short (9 pages). Figure 1 and Figure 2 are the core result: transferability of features across layers. This paper quantifies WHY transfer learning works — early layers transfer universally, later layers transfer only when domains are similar.
   - **What to take away:** "Features from early layers are general; features from later layers are specific." This is the theoretical foundation for choosing which VGG layers to freeze.

3. **Gatys et al. (2015) — A Neural Algorithm of Artistic Style**
   - URL: https://arxiv.org/abs/1508.06576
   - *Read for:* Section 1 and Figure 1 only (1 page). This paper uses VGG16 features to separate "content" (layer activations = what's there) from "style" (gram matrix of activations = how it looks). It's a beautiful demonstration that VGG16 layers encode meaningful semantic hierarchy.
   - **What to take away:** This paper shows that VGG features are not just for classification — they encode rich visual information that can be reused for completely different tasks.

---

## High-Quality Blogs and Tutorials

1. **"A Comprehensive Guide to Fine-Tuning Deep Learning Models" — Flavio Borda**
   - Covers the 3-strategy framework (feature extraction / fine-tuning / full fine-tuning) with code examples.
   - Focus on: the "Decision Framework" section — when to freeze how many layers.

2. **"Transfer Learning from Pre-Trained Models" — Keras documentation**
   - Official Keras guide with complete code examples for VGG16 transfer learning.
   - URL: https://keras.io/guides/transfer_learning/
   - Focus on: "Freezing layers: understanding the `trainable` attribute" and the two-stage fine-tuning approach.

3. **"CS231n Transfer Learning Notes" — Stanford**
   - URL: http://cs231n.github.io/transfer-learning/
   - The canonical academic reference on when and how to use transfer learning.
   - Focus on: The 2×2 grid at the bottom of the page — dataset size vs. domain similarity → which strategy to use.

---

## GitHub Repos Worth Studying

1. **keras-team/keras-applications (keras/applications/vgg16.py)**
   - Production implementation of VGG16. Study how they use `backend`, `preprocess_input`, and `decode_predictions`.
   - Note: this is NOT the same as the tutorial version — it handles multi-backend support and proper weight loading.

2. **fchollet/deep-learning-with-python-notebooks (chapter8_intro_to_dl_for_computer_vision.ipynb)**
   - François Chollet's notebook for Chapter 8 of "Deep Learning with Python" — which covers exactly VGG16 transfer learning and fine-tuning with clear explanations.
   - Study: the comparison of training curves between "frozen base" vs "fine-tuned" — you will reproduce this in Assignment 2.

---

## YouTube Deep-Dives

**"VGGNet Architecture Explained" — Deeplizard (YouTube)**
- Concise 12-minute explanation of VGG16/19 architecture with visual diagrams.
- Focus: the section on "why 3×3 kernels" — this is the most important concept from this lecture.

---

## Tools

**Netron — Neural Network Visualizer**
- URL: https://netron.app
- Drag your `.h5` or `.keras` model file into Netron to get an interactive visualization of the architecture graph.
- Use this to visualize your backbone_v2.py model and verify the layer shapes match what you computed manually.
