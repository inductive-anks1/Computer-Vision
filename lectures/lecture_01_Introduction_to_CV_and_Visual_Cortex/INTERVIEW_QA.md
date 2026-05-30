 # Lecture 1: Introduction to Computer Vision & Visual Cortex
### Interview Questions (~20 High-Probability Questions)

---

## Foundational (asked at all levels)

**Q1. What is Computer Vision? How is it different from Image Processing?**
> A: Computer Vision is the field of enabling machines to understand and interpret images and videos — to extract meaning from them. Image Processing is about transforming images (filtering, resizing, enhancing) without necessarily understanding their content. CV is the higher-level goal; image processing is often a tool used within CV pipelines.

**Q2. What is a pixel?**
> A: A pixel (picture element) is the smallest unit of a digital image. It stores a numeric intensity value representing the amount of light at a specific grid position. In an 8-bit image, values range from 0 (black) to 255 (white).

**Q3. What is the shape of a grayscale image vs an RGB image in NumPy?**
> A: Grayscale: `(H, W)` — a 2D array. RGB: `(H, W, 3)` — a 3D array where the last dimension holds the three colour channels. OpenCV actually returns BGR, so when loaded with `cv2.imread()` the shape is `(H, W, 3)` in BGR order.

**Q4. Why do pixel values range from 0 to 255?**
> A: Standard images use 8 bits per channel. 2^8 = 256 possible values, indexed 0 through 255. This is sufficient precision that the human eye cannot perceive the quantisation steps — gradients appear smooth. The dtype is `uint8` (unsigned 8-bit integer).

**Q5. What does OpenCV's `image.shape` return and what does each dimension mean?**
> A: It returns a tuple `(height, width, channels)`. For a 225×225 RGB image: `(225, 225, 3)`. Height is the number of rows, width is the number of columns, and channels is 3 for colour (or absent/1 for grayscale).

---

## Intermediate (1–2 years experience level)

**Q6. What is the "semantic gap" in Computer Vision?**
> A: The semantic gap is the difference between the low-level pixel values a machine stores (e.g., `[10, 10, 16]`) and the high-level meaning a human perceives (e.g., "that's a person's face"). Bridging this gap — going from raw numbers to understanding — is the core challenge of CV.

**Q7. Why does OpenCV read images in BGR instead of RGB?**
> A: It is a legacy convention from the early days of OpenCV when BGR was common in video hardware and Windows bitmap formats. Always convert with `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` before displaying with matplotlib or passing to models trained on RGB data. Forgetting this is one of the most common bugs in OpenCV.

**Q8. Explain the hierarchy in the human visual cortex — V1, V2/V4, IT.**
> A: The visual cortex processes images in stages. V1 (primary visual cortex) detects oriented edges and basic patterns. V2 and V4 detect shapes, textures, and colours. The Inferotemporal (IT) cortex recognises complex objects like faces and animals. Each stage builds on the previous — simple patterns are combined into increasingly complex representations. This hierarchy directly inspired CNN architecture.

**Q9. What did Hubel and Wiesel discover in their cat experiments?**
> A: They discovered two types of neurons in the visual cortex. Simple cells respond to oriented edges at a specific position and angle — they are both position-sensitive and orientation-sensitive. Complex cells respond to oriented edges regardless of exact position, displaying spatial invariance. This proved the brain processes vision hierarchically, with different neurons detecting different features, and directly inspired the design of convolutional neural networks.

**Q10. What is the difference between a simple cell and a complex cell in the visual cortex?**
> A: A simple cell fires only when an edge appears at a specific orientation AND a specific location in the visual field. A complex cell fires when an edge appears at a specific orientation but at ANY location within its receptive field — it is position-invariant. Simple cells map to conv filters in CNNs; complex cells map to max pooling (which provides position invariance).

**Q11. Why do CNNs outperform MLPs for image data? Give three reasons.**
> A: (1) Spatial awareness — CNNs use local filters that capture neighbourhood relationships between pixels; MLPs treat all pixels as independent. (2) Weight sharing — the same filter is applied across the entire image, drastically reducing parameters. (3) Hierarchical feature learning — CNNs build up from edges to shapes to objects, matching how the visual cortex works. MLPs have none of these properties.

**Q12. What is the grayscale conversion formula and why are the weights unequal?**
> A: `gray = 0.299×R + 0.587×G + 0.114×B`. The weights are unequal because the human eye is most sensitive to green (~59%), less to red (~30%), and least to blue (~11%). Using equal weights (0.333 each) would produce images that look perceptually wrong — greens would appear too dim and blues too bright.

**Q13. What is translation invariance and why does it matter for vision?**
> A: Translation invariance means the ability to recognise a pattern regardless of where it appears in the image. A stop sign in the top-left corner and one in the bottom-right are the same object — a good model should recognise both. CNNs achieve this through weight sharing (same filter everywhere) and pooling. MLPs lack this — moving an object even a few pixels produces a completely different input vector.

---

## Advanced / Tricky

**Q14. If an image is 1920×1080 pixels and RGB, how many total values are stored?**
> A: 1920 × 1080 × 3 = 6,220,800 values. Each is a uint8 (1 byte), so the total storage is ~6.2 MB uncompressed. JPEG/PNG compression reduces this significantly.

**Q15. What is the computational problem with using a fully connected layer directly on a 224×224 RGB image?**
> A: 224×224×3 = 150,528 input values. A single fully-connected layer with 1,000 neurons requires 150,528 × 1,000 = 150.5 million weight parameters — just for one layer. This is computationally prohibitive and statistically impossible to train without massive overfitting. CNNs solve this with local filters and weight sharing.

**Q16. What happens when you do arithmetic on uint8 arrays in NumPy without converting to float first?**
> A: NumPy uint8 arithmetic wraps around. 255 + 1 = 0. 0 - 1 = 255. This silently corrupts your pixel values. Always convert to float32 before any arithmetic: `img.astype(np.float32)`. Then clip and convert back to uint8 if needed.

**Q17. Why were GPUs critical to the 2012 AlexNet breakthrough?**
> A: Training a deep CNN requires billions of floating-point multiplications per forward pass, repeated for millions of images over many epochs. CPUs process these sequentially. GPUs have thousands of small parallel cores optimised for exactly this kind of matrix multiplication — they reduced training time from months (on CPU) to days. Without GPUs, deep learning at scale was simply not feasible.

**Q18. OpenCV reads in BGR. If you feed a BGR image directly to a PyTorch/TensorFlow model trained on RGB, what happens?**
> A: The model's colour perception will be wrong. The red and blue channels are swapped — what the model expects as red input will receive blue values and vice versa. For tasks like object detection this may still partially work (edges and textures are colour-independent), but colour-dependent features (detecting a red stop sign, for example) will be incorrect. Always convert BGR → RGB before feeding to any model trained on standard RGB data.

---

## Common Misconceptions

**Q19. "A higher resolution image always means better model performance." Is this true?**
> A: Not necessarily. Higher resolution means more pixels — more information, but also more computation and memory. Most pretrained models are trained on fixed sizes (224×224, 299×299). A 4K image must be downsampled anyway. More pixels only help if: (a) the model can process them, and (b) the extra detail is actually discriminative for the task. For many classification tasks, 224×224 captures enough information.

**Q20. "Grayscale conversion loses no useful information for object recognition." Agree or disagree?**
> A: Disagree — it depends on the task. For detecting shapes and edges, grayscale often contains enough information. But colour is a strong discriminative feature in many real-world cases: detecting ripe (red) vs unripe (green) fruit, identifying a traffic light state (red/yellow/green), or distinguishing a blue car from a yellow one. In autonomous driving, colour is critical — a red traffic light looks identical to a green one in grayscale.
