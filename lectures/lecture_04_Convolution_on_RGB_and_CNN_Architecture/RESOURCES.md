# Lecture 4: Convolution on RGB Images, Multi-Kernel CNNs & Parameter Counting
### Resources & Further Reading

---

## Landmark Papers

1. **LeCun et al. (1998) — "Gradient-Based Learning Applied to Document Recognition" (LeNet)**
   - Read Section 2.1: "Convolutional Layers" and Section 2.3: "Sub-sampling Layers." This is where the N-kernel architecture (multiple filters producing multiple feature maps) is first rigorously described. The parameter counting described in this lecture follows exactly LeCun's notation.
   - Read the diagram on page 7 carefully — it shows the exact multi-channel architecture you studied today.
   - [PDF](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf)

2. **Krizhevsky, Sutskever & Hinton (2012) — "ImageNet Classification with Deep CNNs" (AlexNet)**
   - AlexNet takes 224×224×3 RGB input. Section 3.5: "Local Response Normalisation" and Section 4: "Reducing Overfitting" are directly relevant (dropout, data augmentation).
   - The key observation: AlexNet's first-layer 11×11×3 kernels, when visualised, look like colour-selective Gabor filters and Sobel-style detectors. This is the empirical proof that CNNs re-discover the same features you handcrafted in Lectures 2–3.
   - [arXiv:1404.5997](https://arxiv.org/abs/1404.5997)

3. **Zeiler & Fergus (2014) — "Visualizing and Understanding Convolutional Networks"**
   - The landmark paper that first showed what CNN layers actually learn. Figures 2–3 show visualisations of first-layer (edges, colours) and second-layer (textures, shapes) kernels learned on ImageNet.
   - After this lecture, you have enough context to read Section 1 (intro) and Section 3 (visualisation approach) meaningfully.
   - [arXiv:1311.2901](https://arxiv.org/abs/1311.2901)

---

## Books / Book Chapters

1. **"Dive into Deep Learning" (d2l.ai) — Free online**
   - Chapter 7.4: Multiple Input and Multiple Output Channels — exact derivation of multi-channel convolution, with NumPy and PyTorch code side by side. This is the authoritative reference for the material in this lecture.
   - Chapter 7.6: Convolutional Neural Networks (LeNet) — shows how to assemble multiple conv layers end-to-end
   - [d2l.ai/chapter_convolutional-neural-networks/channels.html](https://d2l.ai/chapter_convolutional-neural-networks/channels.html)

2. **"Deep Learning" — Goodfellow, Bengio, Courville**
   - Chapter 9.2: Motivation — explains weight sharing and local connectivity (the difference from MLP)
   - Chapter 9.5: Variants of the Basic Convolution Function — covers multi-channel convolution rigorously
   - [deeplearningbook.org](https://www.deeplearningbook.org)

3. **"Deep Learning with Python" — Chollet (2nd ed)**
   - Chapter 8.2: Training a Convnet from Scratch — the book version of the Keras model you built in class. Chollet walks through every line of code, explaining why each layer choice was made.
   - Chapter 9.4: Interpreting What Convnets Learn — visualising kernels and feature maps (directly relevant to CNN Explainer)

---

## Courses / Lecture Notes

1. **Stanford CS231n — Convolutional Neural Networks**
   - Notes: "ConvNet Architectures" — the definitive written explanation of how multi-channel convolution works and why the input depth of kernels must match the previous layer's output depth.
   - Specifically: the "Brain/Neuron View" subsection which maps CNN neurons to biological neurons
   - [cs231n.github.io/convolutional-networks/](https://cs231n.github.io/convolutional-networks/)

2. **Andrej Karpathy — CS231n 2016, Lecture 5 (YouTube)**
   - Minutes 20–45: RGB convolution, multi-channel input, parameter counting worked on the whiteboard.
   - This is the best video resource for this exact lecture's material.

3. **fast.ai — Practical Deep Learning, Lesson 4**
   - Jeremy Howard builds a CNN in PyTorch for image classification. He emphasises checking parameter counts via `model.summary()` and understanding why the numbers are what they are.

---

## Blogs & Articles

1. **"A Comprehensive Guide to Convolutional Neural Networks" — Towards Data Science (Sumit Saha)**
   - One of the most widely cited TDS articles on CNNs. The multi-channel convolution section has excellent step-by-step diagrams showing how the 3D kernel slides over a 3D input.
   - Search: "Towards Data Science Sumit Saha comprehensive guide CNN"

2. **"How Do Convolutional Layers Work in Deep Learning Networks?" — Machine Learning Mastery (Jason Brownlee)**
   - Practical, grounded explanation with diagrams. Specifically covers how a 3×3×3 kernel produces one feature map and how N kernels produce N feature maps.
   - Search: "Machine Learning Mastery how do convolutional layers work"

3. **"Understanding CNN Architecture" — colah's blog (Christopher Olah)**
   - Olah's visual treatment of feature maps and what they represent. The section on "groups of features" directly explains why you want N filters at each layer.
   - [colah.github.io](https://colah.github.io)

4. **"Number of Parameters in a CNN" — Towards Data Science**
   - Dedicated article walking through parameter counting for every layer type: Conv2D, Dense, MaxPool, BatchNorm. A must-read before any interview.
   - Search: "TDS number of parameters CNN layer by layer"

5. **"Color in Deep Learning: Does Your Network See in Color?" — distill.pub adjacent discussion**
   - Why colour information matters for visual recognition tasks and how CNN filters learn colour-selective responses. Relevant to the self-driving car use case.

---

## YouTube / Videos

1. **3Blue1Brown — "But what is a neural network?" (Chapter 1)**
   - Even though this covers MLPs, Grant's visual treatment of "weights" and "activations" is the cleanest intuition for understanding that CNN kernels ARE weights and the training process is identical.

2. **Deeplizard — "CNN Filters and Kernels" (YouTube)**
   - 10-minute video showing how a 3D kernel slides over a 3D input with animations. The "depth matching" concept is shown visually in a way that's hard to describe with text alone.
   - Search: "Deeplizard CNN filters and feature maps"

3. **Brandon Rohrer — "How Convolutional Neural Networks Work" (YouTube)**
   - The best single YouTube video for building intuition about what each layer does. Brandon draws everything by hand, step by step. Highly recommended before starting assignments.
   - Search: "Brandon Rohrer how convolutional neural networks work"

4. **Karpathy — Neural Networks: Zero to Hero, "Building makemore"**
   - While this builds an MLP (not CNN), watching Karpathy trace the exact same forward→loss→backward→update cycle helps cement that CNNs use the same training loop.

---

## Interactive Visualizations

1. **CNN Explainer — poloclub.github.io/cnn-explainer**
   - The tool from this lecture. Load it in a browser: watch a tiny CNN process an image in real time. Click on any neuron to see its activation map, kernel weights, and receptive field. This is required viewing before Assignment 4.
   - GitHub repo: [github.com/poloclub/cnn-explainer](https://github.com/poloclub/cnn-explainer)

2. **Kernel Visualizer — setosa.io/ev/image-kernels**
   - You used this in Lecture 2. Now look at it again with the new context: each slider you move is changing a weight value in a single-channel kernel. In a full RGB CNN, there would be 3 of these coupled together.

3. **TensorFlow Playground — playground.tensorflow.org**
   - Visualises MLP training in real time. Since CNN training is identical to MLP training (same forward pass, same backprop), this gives you concrete visual intuition for what "the network learning weights" looks like dynamically.

4. **What Neural Networks See — experiments.withgoogle.com/what-neural-nets-see**
   - Google's interactive tool showing what each layer of InceptionV3 "sees." The first layers show colour blobs and edges; the deeper layers show recognizable objects. Directly supports Section 3 and 4 of NOTES_MASTER.

---

## GitHub Repos

1. **cs231n/cs231n.github.io**
   - [github.com/cs231n/cs231n.github.io](https://github.com/cs231n/cs231n.github.io)
   - The raw markdown for Stanford CS231n notes. Read `convolutional-networks.md` — you can see every line of explanation and the accompanying diagrams. Excellent for studying.

2. **vdumoulin/conv_arithmetic**
   - [github.com/vdumoulin/conv_arithmetic](https://github.com/vdumoulin/conv_arithmetic)
   - Already referenced in Lecture 3. Now look at the multi-channel GIFs specifically — they show how depth is collapsed in a single convolution operation.

---

## Official Docs

1. **Keras — `tf.keras.layers.Conv2D`**
   - Pay close attention to the `filters` parameter (= N kernels), `kernel_size`, `padding`, `activation`. The `input_shape` argument — understanding why it's `(H, W, C_in)` is the entire point of this lecture.
   - [keras.io/api/layers/convolution_layers/convolution2d/](https://keras.io/api/layers/convolution_layers/convolution2d/)

2. **PyTorch — `torch.nn.Conv2d`**
   - Parameters: `in_channels` (= C_in), `out_channels` (= N_filters). The relationship between these two determines the kernel depth and the total parameter count.
   - [pytorch.org/docs/stable/generated/torch.nn.Conv2d.html](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)

3. **Keras — `model.summary()` and `model.count_params()`**
   - How to programmatically get parameter counts. Always run this after building a model to verify your manual calculation.
   - Search: "Keras model summary count params documentation"

4. **NumPy — `np.einsum`**
   - The most elegant way to implement multi-channel convolution: `np.einsum('hwc,hwc->', patch, kernel)` computes the full 3D dot product in one line. Understanding einsum notation is valuable for writing efficient convolution code.
   - [numpy.org/doc/stable/reference/generated/numpy.einsum.html](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html)
