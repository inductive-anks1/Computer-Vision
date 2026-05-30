# Lecture 1: Introduction to Computer Vision & Visual Cortex
### Resources & Further Reading

---

## Landmark Papers

1. **Hubel & Wiesel (1962) — "Receptive fields, binocular interaction and functional architecture in the cat's visual cortex"**
   - *Journal of Physiology*
   - Read for: The original experimental evidence for hierarchical feature detection — simple cells, complex cells, orientation selectivity. This is the neuroscience behind every CNN ever built.
   - [Free access via PubMed](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1359523/)

2. **LeCun et al. (1998) — "Gradient-Based Learning Applied to Document Recognition" (LeNet)**
   - Read for: The first serious CNN paper. Section I and II explain the motivation for using convolutional layers over fully connected layers — directly relevant to what this lecture teaches.
   - [PDF on LeCun's website](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf)

3. **Krizhevsky, Sutskever & Hinton (2012) — "ImageNet Classification with Deep Convolutional Neural Networks" (AlexNet)**
   - Read for: The 2012 breakthrough paper. Section 1 (Introduction) explains exactly why deep CNNs work and what changed in 2012. Essential context for the historical timeline.
   - [PDF on NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf)

---

## Books / Book Chapters

1. **"Deep Learning" — Goodfellow, Bengio & Courville (2016)**
   - Chapter 9: Convolutional Networks — covers the biological motivation, the problem with MLPs for images, and the core ideas behind CNNs
   - [Free online at deeplearningbook.org](https://www.deeplearningbook.org/contents/convnets.html)

2. **"Dive into Deep Learning" (d2l.ai) — Zhang et al.**
   - Chapter 7.1: From Fully Connected to Convolutions — outstanding intuition-first explanation of why spatial structure matters
   - [Free online](https://d2l.ai/chapter_convolutional-neural-networks/why-conv.html)

3. **"Computer Vision: Algorithms and Applications" — Richard Szeliski (2022)**
   - Chapter 1: Introduction — broad survey of what CV is, where it fits, and its history
   - [Free PDF (2nd edition)](https://szeliski.org/Book/)

---

## Courses / Lecture Notes

1. **Stanford CS231n — Convolutional Neural Networks for Visual Recognition**
   - Lecture 1: Introduction to CV and deep learning history
   - Lecture notes are exceptionally well written — the gold standard for this field
   - [Course notes](https://cs231n.github.io/)

2. **fast.ai — Practical Deep Learning for Coders**
   - Lesson 1: Is it a bird? — incredibly practical hands-on intro to image classification
   - Builds intuition through doing rather than theory
   - [fast.ai course](https://course.fast.ai/)

3. **Andrej Karpathy's CS231n (2016) — Lecture 1**
   - Even though the course has been updated, Karpathy's original lecture delivery on the history and motivation of CV is outstanding
   - Available on YouTube — search "CS231n 2016 Lecture 1 Karpathy"

---

## Blogs & Articles

1. **"CS231n: Image Classification Pipeline" — Stanford Course Notes**
   - Not a blog but structured like one — very readable walkthrough of images as arrays, pixel values, and the challenge of visual recognition
   - [Link](https://cs231n.github.io/classification/)

2. **"A Beginner's Guide to Computer Vision" — Towards Data Science**
   - Good overview of CV applications and the historical arc from handcrafted features to deep learning
   - Search on Towards Data Science (Medium): "Beginner's Guide to Computer Vision"

3. **"How Computers See: Intro to Convolutional Neural Networks" — Towards Data Science**
   - Excellent intuition for why CNNs work, with great visual diagrams of the hierarchical feature learning process
   - Bridges the Hubel & Wiesel story to CNN architecture

4. **Distill.pub — "Feature Visualization"**
   - Visually demonstrates what different layers of a CNN actually learn — the best way to see the hierarchy in action
   - [distill.pub/2017/feature-visualization](https://distill.pub/2017/feature-visualization/)

---

## YouTube / Videos

1. **3Blue1Brown — "But what is a neural network?"**
   - 19 minutes. Best visual intuition for what neural networks are computing. Watch before going deeper into CNNs.
   - Search: "3Blue1Brown neural network"

2. **Andrej Karpathy — Stanford CS231n Lecture 1 (2016)**
   - The historical arc of CV told by one of the field's best communicators. Sets the perfect mental context for this entire course.

3. **Yannic Kilcher — AlexNet paper walkthrough**
   - Deep dive into the 2012 breakthrough paper with commentary on why each design decision mattered
   - Search: "Yannic Kilcher AlexNet"

4. **Two Minute Papers — "What is Computer Vision?"**
   - Short, high-energy overview of the field's achievements — great for motivation

---

## GitHub Repos

1. **opencv/opencv** — The official OpenCV repository
   - [github.com/opencv/opencv](https://github.com/opencv/opencv)
   - Study the Python tutorials folder: `samples/python/`

2. **d2l-ai/d2l-en** — Interactive notebooks for the Dive into Deep Learning textbook
   - [github.com/d2l-ai/d2l-en](https://github.com/d2l-ai/d2l-en)
   - Chapter 7 notebooks are directly relevant

---

## Interactive Visualizations

1. **CNN Explainer** — poloclub.github.io/cnn-explainer
   - The best interactive visualization of how a CNN processes an image layer by layer. Watch a real image go through convolution, ReLU, and pooling in real time. Use this after every lecture in the first half of this course.

2. **Distill — "Feature Visualization"** (linked above)
   - Interactive — lets you see what individual neurons in a trained CNN have learned to detect. Directly shows the Hubel & Wiesel hierarchy in a real network.

---

## Official Docs

1. **OpenCV Python Tutorials** — docs.opencv.org
   - [Getting Started with Images](https://docs.opencv.org/4.x/db/deb/tutorial_display_image.html)
   - [Basic Operations on Images](https://docs.opencv.org/4.x/d3/df2/tutorial_py_basic_ops.html)
   - Read these two pages — they cover everything done in the Lecture 1 code notebook

2. **NumPy Documentation — Array basics**
   - [numpy.org/doc/stable/user/basics.html](https://numpy.org/doc/stable/user/basics.html)
   - Since images are NumPy arrays, solid NumPy fundamentals are mandatory
