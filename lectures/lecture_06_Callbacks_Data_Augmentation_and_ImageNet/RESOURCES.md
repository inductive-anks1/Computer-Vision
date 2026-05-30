# Lecture 6 — Resources: Callbacks, Data Augmentation, and ImageNet

---

## Landmark Papers

1. **Krizhevsky, Sutskever & Hinton (2012) — ImageNet Classification with Deep Convolutional Neural Networks (AlexNet)**
   - The paper that started the deep learning revolution. AlexNet won ILSVRC 2012 with a 15.3% top-5 error vs. 26.2% for the runner-up.
   - *Read for:* Section 4 (Reducing Overfitting) — covers dropout (their invention), data augmentation (random crops + horizontal flips). These techniques are exactly what this lecture teaches.
   - Link: https://proceedings.neurips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf

2. **Cubuk et al. (2019) — AutoAugment: Learning Augmentation Strategies from Data**
   - Google Brain paper that treats augmentation as a search problem. Instead of hand-picking rotation/flip/zoom, AutoAugment searches for the optimal augmentation policy per dataset.
   - *Read for:* Introduction and Figure 1 — understand why augmentation choices matter and how much they can differ by dataset.
   - Link: https://arxiv.org/abs/1805.09501

3. **Srivastava et al. (2014) — Dropout: A Simple Way to Prevent Neural Networks from Overfitting**
   - The Dropout paper. Relates directly to callbacks because Dropout and EarlyStopping are two different tools for the same problem (overfitting).
   - *Read for:* Section 2 — the core idea. Understanding why Dropout works gives you intuition for all regularization techniques.
   - Link: https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf

---

## High-Quality Blogs and Tutorials

1. **"A Gentle Introduction to Using Callbacks in Keras" — Jason Brownlee (ML Mastery)**
   - Covers every built-in Keras callback with minimal code examples. Good reference when you forget exact parameter names.
   - Focus on: ModelCheckpoint `save_best_only`, EarlyStopping `restore_best_weights`, ReduceLROnPlateau `factor`.

2. **"The Effectiveness of Data Augmentation in Image Classification using Deep Learning" — Luis Perez & Jason Wang (Stanford)**
   - Short paper (8 pages) showing empirical results of each augmentation type on CIFAR-10. Includes ablation tables.
   - Focus on: Table 1 — which augmentations help the most (horizontal flip is almost always positive; rotation helps for rotation-invariant tasks, hurts for orientation-sensitive ones).

3. **Keras Documentation — ImageDataGenerator**
   - Official docs with every parameter explained.
   - URL: https://keras.io/api/preprocessing/image/#imagedatagenerator-class

---

## GitHub Repos Worth Studying

1. **albumentations-team/albumentations**
   - The professional alternative to ImageDataGenerator for augmentation. Supports 70+ augmentation transforms including weather simulation (rain, fog, snow) and optical distortion — directly relevant to self-driving.
   - Study: `examples/example.ipynb` — 5 minutes to get the intuition of how it differs from Keras augmentation.

2. **keras-team/keras-io (guides/training_with_built_in_methods)**
   - Official Keras guide on callbacks. Contains working code for every callback including `LambdaCallback` (build your own) and `CSVLogger`.
   - Study: The callback section starting at "Using callbacks".

---

## YouTube Deep-Dive

**"Training Neural Networks" — CS231n Stanford Lecture 6 (Andrej Karpathy)**
- Covers learning rate schedules (exactly what ReduceLROnPlateau automates), weight initialization, and regularization.
- Focus on: Learning rate decay section (minutes 25–40). Seeing the loss curves for different learning rate schedules explains WHY ReduceLROnPlateau helps.

---

## Tools

**TensorBoard**
- Run: `tensorboard --logdir logs/fit`
- Then open `http://localhost:6006` in your browser
- The Scalars tab replaces all your `matplotlib` training curve plots with an interactive, multi-run dashboard.

**Albumentations Augmentation Gallery**
- URL: https://albumentations.ai/docs/
- Visual gallery of every augmentation with examples. Bookmark for Assignment 4.
