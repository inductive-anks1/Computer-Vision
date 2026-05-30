# Lecture 3: Padding, Strides & Pooling
### Resources & Further Reading

---

## Landmark Papers

1. **Hubel & Wiesel (1962) — "Receptive Fields, Binocular Interaction and Functional Architecture in the Cat's Visual Cortex"**
   - The original paper establishing simple cells vs complex cells in V1. Complex cells are the biological analogue of max pooling — they respond to an oriented edge regardless of exact position within their receptive field. Re-reading Section 3 ("Complex Cells") now that you know about pooling will hit differently.
   - Historical note: Hubel & Wiesel won the Nobel Prize in 1981 for this line of work. The cat experiment started with a simple accident — they accidentally scratched a glass slide while inserting it into the projector, and noticed the cat's neuron fired in response to the moving edge of the scratch. Science at its best.

2. **LeCun et al. (1998) — "Gradient-Based Learning Applied to Document Recognition" (LeNet)**
   - Read Section 2.3: "Sub-sampling Layers." This is the original description of pooling (they call it sub-sampling) in a CNN. LeCun uses average pooling and explains why: reduce sensitivity to exact position of the extracted features. The language maps directly to what you learned in this lecture.
   - [PDF](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf)

3. **Springenberg et al. (2014) — "Striving for Simplicity: The All Convolutional Net"**
   - Key argument: you can replace max pooling entirely with strided convolutions. The network performs comparably while being architecturally simpler. Directly relevant to the stride-vs-pooling trade-off discussed in this lecture.
   - This is why ResNet uses `stride=2` convolutions to downsample instead of max pool layers.
   - [arXiv:1412.6806](https://arxiv.org/abs/1412.6806)

4. **Lin et al. (2013) — "Network in Network" (Global Average Pooling paper)**
   - Introduced Global Average Pooling as a replacement for the large fully-connected layers at the end of CNNs. The argument: each channel in the final feature map should represent one semantic concept, and averaging it forces the network to encode that concept globally. GAP is now standard in most modern architectures.
   - [arXiv:1312.4400](https://arxiv.org/abs/1312.4400)

---

## Books / Book Chapters

1. **"Dive into Deep Learning" (d2l.ai) — Free online**
   - Chapter 7.3: Padding and Stride — exact derivation of the output size formula with worked examples and interactive code. The best written reference for this topic.
   - Chapter 7.4: Multiple Input and Multiple Output Channels
   - Chapter 7.5: Pooling — covers max pooling, avg pooling, and their forward + backward pass
   - [d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html](https://d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html)

2. **"Computer Vision: Algorithms and Applications" — Szeliski (2022) — Free PDF**
   - Chapter 3.3: More neighbourhood operators — discusses the role of spatial aggregation (pooling) in building scale-invariant features
   - Chapter 5.4: Spatial pyramid matching — how hierarchical pooling builds up from pixel-level to region-level features
   - [szeliski.org/Book/](https://szeliski.org/Book/)

3. **"Deep Learning" — Goodfellow, Bengio, Courville**
   - Chapter 9.3: Pooling — authoritative treatment covering translation invariance proofs, why max pooling works, and connections to rectifier units
   - Chapter 9.4: Convolution and Pooling as an Infinitely Strong Prior — explains what inductive bias pooling introduces (local invariance)
   - [deeplearningbook.org](https://www.deeplearningbook.org)

4. **"Deep Learning with Python" — Chollet (2nd ed)**
   - Chapter 8.1.4: Padding in conv layers — very accessible explanation of why "same" padding is the default choice
   - Chapter 8.2: Max pooling — written with Keras examples so you can run the code immediately

---

## Courses / Lecture Notes

1. **Stanford CS231n — Convolutional Neural Networks for Visual Recognition**
   - Notes: "Spatial Arrangement" section — exact derivation of `floor((W − F + 2P)/S + 1)` with all edge cases
   - Notes: "Pooling Layer" section — diagrams of max pooling with stride=2
   - [cs231n.github.io/convolutional-networks/#pool](https://cs231n.github.io/convolutional-networks/#pool)

2. **Andrej Karpathy — CS231n 2016 Lecture 5 (YouTube)**
   - Minutes 40–65: padding, stride, and pooling explained on the whiteboard with worked examples
   - The moment around minute 52 where Karpathy draws the receptive field growing through layers is worth pausing and re-drawing yourself

3. **MIT 6.034 — Artificial Intelligence (Patrick Winston)**
   - Lecture 12B: Neural Nets — discusses the biological motivation for spatial invariance in feature detection. Winston draws the connection between complex cells and pooling more explicitly than most deep learning courses.
   - Search: "MIT 6.034 neural nets Patrick Winston" on YouTube

4. **fast.ai — Practical Deep Learning, Lesson 4**
   - Jeremy Howard walks through padding and stride in Keras/PyTorch. Practical-first approach — he shows what happens to tensor shapes at each layer with print statements, which is the fastest way to build intuition.

---

## Blogs & Articles

1. **"A Guide to Convolution Arithmetic for Deep Learning" — Dumoulin & Visin (2016)**
   - The single most thorough reference for output size formulas — covers every combination of padding, stride, dilation, and transposed convolution. Has animations for each case.
   - [arXiv:1603.07285](https://arxiv.org/abs/1603.07285)
   - Also available as an interactive PDF with GIF animations showing the kernel sliding

2. **"An Intuitive Explanation of Convolutional Neural Networks" — ujjwalkarn.me**
   - One of the most widely cited blog posts on CNNs. Has clear diagrams of max pooling and explains translation invariance in plain language. Very high quality.
   - Search: "ujjwalkarn intuitive explanation convolutional neural networks"

3. **"Visualizing and Understanding Convolutional Networks" — Medium summary**
   - Summarises the Zeiler & Fergus 2014 paper that first visualised what CNN layers actually learn. By Lecture 3 you have enough context to appreciate what those visualisations show: first layer → edges, second layer → shapes/textures, deep layers → object parts.

4. **"What is Global Average Pooling?" — paperswithcode.com blog**
   - Clear explanation of GAP with architecture diagrams showing how it replaces flatten+FC. Directly relevant to Assignment 3.
   - Search: "paperswithcode global average pooling"

5. **"Understanding Receptive Fields" — Towards Data Science**
   - Excellent article on how receptive fields grow through depth, with formulas and diagrams. Read this alongside Section 6 of the master notes.
   - Search: "towards data science understanding receptive fields CNN"

---

## YouTube / Videos

1. **3Blue1Brown — "But what is a neural network?" (Chapter 1)**
   - Even if you've seen this before, watch the segment on how the last layer's activations represent learned features. Grant Sanderson's visual style makes the "feature vector as embedding" concept click.

2. **Computerphile — "Max Pooling in Convolutional Neural Networks"**
   - 8-minute explanation with animations. Shows max pooling sliding across a real feature map. The best quick visual reference for pooling mechanics.
   - Search: "Computerphile max pooling convolutional"

3. **DeepMind / Lex Fridman — "How CNNs Work" (Visual explanation)**
   - Covers the full conv→pool→flatten→FC pipeline with animations. Watch specifically the segment on how spatial dimensions shrink layer by layer.

4. **Yannic Kilcher — "Striving for Simplicity: The All Convolutional Net"**
   - Paper walkthrough of the Springenberg 2014 paper (listed above). Yannic explains the argument for replacing max pooling with strided convolutions and why it matters architecturally.

---

## GitHub Repos

1. **vdumoulin/conv_arithmetic** — [github.com/vdumoulin/conv_arithmetic](https://github.com/vdumoulin/conv_arithmetic)
   - The code behind the "Convolution Arithmetic" paper. Contains GIF animations for every combination of padding, stride, and transposed convolution. Clone it and run the animations.

2. **pytorch/vision — torchvision/models/resnet.py**
   - Look at how ResNet uses `stride=2` in its downsampling convolutions (search for `stride=2` in the file). This is the real-world version of what you implement from scratch in Assignment 3.

3. **keras-team/keras — keras/layers/convolutional**
   - Source for `Conv2D` and `MaxPooling2D`. The parameter names (`padding='same'`, `strides=(2,2)`) are exactly what you will use in the pipeline assignments from Lecture 6 onward.

---

## Interactive Visualizations

1. **CNN Explainer — poloclub.github.io/cnn-explainer**
   - Click on a pooling layer in the interactive diagram and watch the 2×2 max operation slide across the feature map in real time. This is the best visual for pooling.

2. **Convolution Visualizer — ezyang.com/convolution.html**
   - Interactive demo letting you change padding and stride and see the output size update live. Run through all the cases from the output size formula table in NOTES_MASTER.md.

3. **Receptive Field Calculator — fomoro.com/research/receptive-fields**
   - Enter your architecture (layer by layer) and it computes the effective receptive field at each layer. Use it to verify the receptive field formulas from Section 6 of the notes.

---

## Official Docs

1. **PyTorch — `torch.nn.Conv2d`**
   - Parameters: `in_channels`, `out_channels`, `kernel_size`, `stride`, `padding`. Read all parameter descriptions — this is what you will use from Lecture 6 onward.
   - [pytorch.org/docs/stable/generated/torch.nn.Conv2d.html](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)

2. **PyTorch — `torch.nn.MaxPool2d` and `torch.nn.AvgPool2d`**
   - Note the `ceil_mode` parameter — controls whether the formula uses `floor` or `ceil` for output size. This is a common source of shape mismatches when building architectures.
   - [pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html](https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html)

3. **TensorFlow/Keras — `tf.keras.layers.Conv2D`**
   - The `padding` parameter: `'valid'` (no padding) vs `'same'` (preserve size). The default is `'valid'` — this surprises many beginners who expect spatial dimensions to stay constant.
   - [keras.io/api/layers/convolution_layers/convolution2d/](https://keras.io/api/layers/convolution_layers/convolution2d/)

4. **OpenCV — `cv2.resize` and `cv2.pyrDown`**
   - `cv2.pyrDown` is OpenCV's implementation of Gaussian pyramid downsampling — conceptually similar to average pooling with a Gaussian blur before subsampling. Useful for multi-scale image processing.
   - [docs.opencv.org/4.x/dc/dff/tutorial_py_pyramids.html](https://docs.opencv.org/4.x/dc/dff/tutorial_py_pyramids.html)
