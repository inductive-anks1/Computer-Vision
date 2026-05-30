# Lecture 2: Image Formats, Convolution & Edge Detection
### Resources & Further Reading

---

## Landmark Papers

1. **Sobel & Feldman (1968) — "A 3×3 Isotropic Gradient Operator for Image Processing"**
   - The original paper introducing the Sobel operator. Read for: the exact motivation behind the kernel weights and why the centre row/column gets weight 2. The paper is short and readable.
   - Historical note: was first presented as a class project at Stanford, not formally published until much later. Shows that great ideas don't always start as polished papers.

2. **Canny (1986) — "A Computational Approach to Edge Detection"**
   - John Canny's landmark paper defining what a "good" edge detector means mathematically. Introduces three criteria: good detection, good localisation, and single response. The Canny detector is still the most widely used edge detection algorithm.
   - [PDF via MIT](https://dspace.mit.edu/handle/1721.1/6102)
   - Read for: sections 1–3 — the motivation and the criteria. The maths is dense but the intuition is invaluable.

3. **LeCun et al. (1998) — "Gradient-Based Learning Applied to Document Recognition" (LeNet)**
   - Read Section 2: "Convolutional Neural Networks" — explains exactly why a convolutional layer was chosen over a fully connected layer, using the same spatial locality argument covered in this lecture.
   - [PDF](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf)

---

## Books / Book Chapters

1. **"Computer Vision: Algorithms and Applications" — Szeliski (2022)**
   - Chapter 3.2: Linear filtering — rigorous but accessible treatment of convolution, kernels, and edge detection
   - Chapter 3.3: More neighbourhood operators — blurring, sharpening, gradient operators
   - [Free PDF](https://szeliski.org/Book/)

2. **"Digital Image Processing" — Gonzalez & Woods**
   - Chapter 3: Intensity transformations and spatial filtering — the definitive textbook reference for image filtering
   - Chapter 10: Image segmentation (edge detection section) — Sobel, Prewitt, Canny all covered in depth

3. **"Dive into Deep Learning" (d2l.ai)**
   - Chapter 7.2: Convolutions for Images — derivation of why spatial structure motivates convolution
   - Chapter 7.3: Padding and Stride — directly connects to the output size formula
   - [Free online](https://d2l.ai/chapter_convolutional-neural-networks/conv-layer.html)

---

## Courses / Lecture Notes

1. **Stanford CS231n — Lecture 5: Convolutional Neural Networks**
   - Best written explanation of convolution in the context of deep learning. Covers the operation, output size, parameter sharing, and connection to biological visual cortex.
   - [Notes](https://cs231n.github.io/convolutional-networks/)

2. **First Principles of Computer Vision — Columbia University (YouTube)**
   - Lecture series by Prof. Shree Nayar. The lectures on image filtering and edge detection are outstanding — slow-paced with exceptional visual explanations.
   - Search: "First Principles of Computer Vision Edge Detection"

3. **fast.ai — Practical Deep Learning, Lesson 4**
   - Covers convolutions from a hands-on perspective. Builds intuition for what kernels learn during training.

---

## Blogs & Articles

1. **"Intuitively Understanding Convolutions for Deep Learning" — Towards Data Science**
   - Probably the best single Medium article on convolution. Visual, step-by-step, with animations. Widely cited. Search on TDS by exact title.

2. **"Image Kernels Explained Visually" — setosa.io**
   - An interactive web demo where you can see different kernels applied in real time. Move your mouse over an image to see the kernel sliding. Invaluable for building intuition.
   - [setosa.io/ev/image-kernels](https://setosa.io/ev/image-kernels/)

3. **"Edge Detection Using OpenCV" — PyImageSearch (Adrian Rosebrock)**
   - Practical guide covering Sobel, Laplacian, and Canny in OpenCV with real code and output images. High quality, reliable source.
   - Search: "PyImageSearch edge detection OpenCV"

4. **"Understanding Convolutions" — colah's blog (Christopher Olah)**
   - Deep conceptual treatment of convolution from first principles. Connects 1D convolution to signal processing before extending to 2D images.
   - [colah.github.io/posts/2014-07-Understanding-Convolutions](https://colah.github.io/posts/2014-07-Understanding-Convolutions/)

5. **"Image File Formats — When to Use Each File Type" — 99designs**
   - Clear, non-technical comparison of JPEG vs PNG vs GIF vs SVG. Useful mental model for format selection.

---

## YouTube / Videos

1. **3Blue1Brown — "But what is a convolution?" (2022)**
   - The definitive visual explanation of what convolution is as a mathematical operation. 23 minutes. Watch this before everything else.
   - Search: "3Blue1Brown convolution"

2. **Andrej Karpathy — CS231n 2016, Lecture 5: Convolutional Neural Networks**
   - 75 minutes. Best lecture-format explanation of convolution in CNNs. Karpathy explains the connection between local filters and the visual cortex hierarchy from Lecture 1.

3. **Computerphile — "How Blurs & Filters Work"**
   - 10-minute explainer on image filtering with excellent visualisations. Perfect companion to the class code.
   - Search: "Computerphile image filter convolution"

4. **Computerphile — "Edge Detection"**
   - Covers Sobel and Canny in 12 minutes with visual intuition. Great for solidifying what was done in class.
   - Search: "Computerphile edge detection"

---

## GitHub Repos

1. **scikit-image/scikit-image**
   - [github.com/scikit-image/scikit-image](https://github.com/scikit-image/scikit-image)
   - Study `skimage/filters/edges.py` — readable Python implementation of Sobel, Prewitt, Canny. Compare with your own implementation.

2. **opencv/opencv** — specifically `modules/imgproc/src/deriv.cpp`
   - For the curious: this is how Sobel is implemented in C++ in OpenCV. The algorithm matches exactly what you built manually in class.

---

## Interactive Visualizations

1. **Image Kernels — setosa.io** (listed above)
   - Move a kernel over any image and see the output update live. Best tool for Lecture 2 concepts.

2. **CNN Explainer — poloclub.github.io/cnn-explainer**
   - Shows how the first convolutional layer applies multiple kernels to an image. Directly connects Lecture 2 to what happens in a full CNN.

3. **Distill.pub — "Feature Visualization"**
   - After building intuition for kernels, this shows what kernels a trained CNN actually learns. The first-layer kernels look exactly like Sobel-style edge detectors.
   - [distill.pub/2017/feature-visualization](https://distill.pub/2017/feature-visualization/)

---

## Official Docs

1. **OpenCV — Image Filtering**
   - `cv2.filter2D`, `cv2.Sobel`, `cv2.Laplacian`, `cv2.Canny` — full parameter documentation
   - [docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html](https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html)

2. **OpenCV — Edge Detection Tutorial**
   - Step-by-step OpenCV tutorial covering all major edge detectors with code
   - [docs.opencv.org/4.x/da/d22/tutorial_py_canny.html](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)

3. **NumPy — `np.sum`, `np.convolve`, `np.pad`**
   - The three NumPy functions needed for manual convolution implementation
   - [numpy.org/doc/stable/reference/routines.math.html](https://numpy.org/doc/stable/reference/routines.math.html)

4. **SciPy — `scipy.signal.convolve2d`**
   - Alternative to `cv2.filter2D` for pure Python/NumPy workflows — useful for understanding and testing
   - [docs.scipy.org/doc/scipy/reference/generated/scipy.signal.convolve2d.html](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.convolve2d.html)
