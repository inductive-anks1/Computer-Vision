# Lecture 9 — Resources: Deep Residual Learning and ResNets

---

## The Paper

1. **He et al. (2015) — Deep Residual Learning for Image Recognition**
   - URL: https://arxiv.org/abs/1512.03385
   - This IS the lecture. Read it in full — it is only 12 pages and is one of the clearest papers in deep learning.
   - *Read for:*
     - Section 1 (Introduction): The degradation problem described in 3 paragraphs — this is the motivation
     - Section 3.1 (Residual Learning): The mathematical formulation of F(x) + x — read every sentence
     - Section 3.2 (Identity vs Projection Shortcuts): The two options when dimensions change
     - Section 4 (Experiments, Table 1 and Figure 4): The empirical proof that ResNets fix degradation
   - **What to take away:** The Table 6 error comparison. Understand WHY ResNet-34 beats plain-34 on training error (not just test error).

---

## Supporting Papers

2. **Veit et al. (2016) — Residual Networks Behave Like Ensembles of Relatively Shallow Networks**
   - URL: https://arxiv.org/abs/1605.06431
   - Short, accessible paper (9 pages). Alternative explanation for WHY residual networks work: they implicitly create an ensemble of 2^N shallow networks through unrolling the skip connections.
   - *Read for:* Figure 1 and Section 3. This gives you a second mental model for skip connections beyond the "residual learning" framing.

3. **He et al. (2016) — Identity Mappings in Deep Residual Networks (ResNetV2)**
   - URL: https://arxiv.org/abs/1603.05027
   - Follow-up paper by the same team. Changes the block order to `BN → ReLU → Conv` instead of `Conv → BN → ReLU`. Cleaner gradient flow.
   - *Read for:* Section 2 (Analysis of Shortcut Connections) — Figure 1 comparing different shortcut designs. Optional for this lecture, essential before Lecture 15.

---

## High-Quality Blogs

1. **"Understanding and Coding a ResNet in Keras" — Priya Dwivedi (Towards Data Science)**
   - Covers the bottleneck block with clear diagrams. Matches the class notebook implementation.
   - Focus on: the projection shortcut section with the 1×1 conv math.

2. **"Residual Networks (ResNets) in PyTorch" — PyTorch Official Tutorial**
   - URL: https://pytorch.org/vision/stable/models/resnet.html
   - Even if you don't use PyTorch, reading the official implementation deepens your understanding of how the architecture is structured in production code.

3. **CS231n Notes on ResNet (Stanford)**
   - URL: http://cs231n.stanford.edu/slides/2017/cs231n_2017_lecture9.pdf (slides 52–70)
   - The canonical academic summary of ResNet from Karpathy's course. Clean diagrams of residual blocks.

---

## GitHub Repos

1. **keras-team/keras-applications (keras/applications/resnet.py)**
   - Production Keras implementation of ResNet50. Study `ResNet50`, `stack_fn`, and `block1` vs `block2`.
   - Note: production uses `use_bias=False` before every BatchNorm — verify this against your class notebook.

2. **pytorch/vision (torchvision/models/resnet.py)**
   - The definitive reference implementation. The `BasicBlock` and `Bottleneck` classes are exactly what you'll implement in Assignment 1.

---

## YouTube

**"He et al. ResNet Paper Explained" — Yannic Kilcher**
- 45-minute deep walkthrough of the original paper. Kilcher is exceptional at motivating the math.
- Watch: the first 25 minutes (degradation problem + residual formulation). The rest is for advanced study.
