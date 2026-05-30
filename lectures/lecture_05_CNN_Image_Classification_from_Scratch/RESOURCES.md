# Lecture 5 — Resources: CNN Image Classification from Scratch

---

## Landmark Papers

1. **LeCun et al. (1998) — Gradient-Based Learning Applied to Document Recognition**
   - The original CNN paper. Section 2 introduces the LeNet architecture and the convolutional layer concept.
   - *Read for:* Understanding why CNNs were designed the way they are, and the historical motivation behind each architectural choice.
   - Link: http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf

2. **Simonyan & Zisserman (2014) — Very Deep Convolutional Networks (VGGNet)**
   - Systematic study of how increasing depth affects performance. Uses 3×3 kernels exclusively (like the 4-block CNN you built).
   - *Read for:* Understanding the depth vs. capacity tradeoff. Their Table 1 is a masterclass in architecture ablation.
   - Link: https://arxiv.org/abs/1409.1556

3. **Zeiler & Fergus (2013) — Visualizing and Understanding Convolutional Networks**
   - The paper that shows what CNN filters actually learn, using deconvnets. Directly relevant to the filter/feature map visualization section of this lecture.
   - *Read for:* Section 3 (Visualization with a Deconvnet) — gives a rigorous foundation for what you did with `model.layers[i].get_weights()`.
   - Link: https://arxiv.org/abs/1311.2901

---

## High-Quality Blogs and Tutorials

1. **"A Comprehensive Guide to Convolutional Neural Networks" — Sumit Saha (Towards Data Science)**
   - Clear visual walkthrough of CNNs with diagrams. Covers the exact architecture pattern (conv → pool → conv → pool → flatten → dense) taught in this lecture.
   - Focus on: the "Flattening" section and why it's a bottleneck.

2. **"How to Choose Loss Functions When Training Deep Learning Neural Networks" — Jason Brownlee (ML Mastery)**
   - Covers binary_crossentropy vs categorical_crossentropy vs MSE with code examples.
   - Focus on: "Binary Cross-Entropy Loss" — matches the `sigmoid + binary_crossentropy` combination in this lecture.

3. **Keras ImageDataGenerator Documentation**
   - The official docs for the API used in this lecture. Essential reference.
   - Covers: all augmentation parameters, `flow_from_directory`, `flow_from_dataframe`.
   - URL: https://keras.io/api/preprocessing/image/

---

## GitHub Repos Worth Studying

1. **keras-team/keras-io (examples/vision/image_classification_from_scratch.py)**
   - The official Keras "image classification from scratch" example — cleaner, more modern version of what you did in class (uses `image_dataset_from_directory` instead of `ImageDataGenerator`).
   - Study: the data loading pipeline and how it differs from the class notebook.

2. **fchollet/deep-learning-with-python-notebooks**
   - François Chollet's notebooks for his "Deep Learning with Python" book. Chapter 5 is exactly this lecture (cats vs dogs from scratch).
   - Study: Chapter 5.1 and 5.2 — the progression from baseline CNN to data augmentation to fine-tuning is the roadmap for your next 3 lectures.

---

## YouTube Deep-Dive

**"Visualizing what ConvNets learn" — CS231n Stanford (Andrej Karpathy)**
- Lecture 12 of CS231n. Covers filter visualization, maximally activating patches, saliency maps, class activation maps — the full toolkit for understanding what your network learned.
- Focus: The first 20 minutes on filter visualization and nearest-neighbour feature matching.

---

## Tool: CNN Explainer (Reminder from Lecture 4)

- URL: https://poloclub.github.io/cnn-explainer/
- Now that you've built a full training pipeline, revisit CNN Explainer. Watch the feature maps change as you hover over different input images. Compare to what you saw in the feature map visualization code from this lecture.
