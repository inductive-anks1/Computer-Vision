# Lecture 4: Convolution on RGB Images, Multi-Kernel CNNs & Parameter Counting
### Interview Questions (~20 High-Probability Questions)

---

## Foundational (asked at all levels)

**Q1. What shape does an RGB image have in NumPy? How does this differ from a grayscale image?**
> A: A grayscale image has shape `(H, W)` — a 2D array where each element is one intensity value. An RGB image has shape `(H, W, 3)` — a 3D tensor where each pixel has three values (R, G, B). The third dimension is the channel axis. In OpenCV specifically, images are loaded as `(H, W, 3)` but in BGR order, not RGB.

**Q2. What shape must a convolution kernel have when applied to an RGB image?**
> A: The kernel must have the same depth (channel dimension) as the input. For an RGB image with `C=3`, a 3×3 kernel must be shape `(3, 3, 3)` — 27 total values. At each position `(i,j)`, the kernel performs element-wise multiplication with the `(3, 3, 3)` local patch and sums all 27 products into one scalar. Applying one kernel to an RGB image produces one 2D feature map — the channel dimension is collapsed to 1.

**Q3. If you apply N kernels to an RGB image, what is the shape of the output?**
> A: Each kernel produces one 2D feature map. N kernels produce N feature maps which are stacked along the channel dimension. Output shape: `(out_h, out_w, N)`. For a 6×6×3 input with a 3×3×3 kernel and no padding: `out_h = out_w = 6−3+1 = 4`. With N=10 kernels: output is `(4, 4, 10)`.

**Q4. How many parameters does a Conv2D layer with 16 filters, kernel_size=3×3, on a 3-channel RGB input have?**
> A: Each filter has `3×3×3 + 1 = 28` parameters (27 weights + 1 bias). 16 filters: `16 × 28 = 448`. This can be verified with Keras: `Conv2D(16, (3,3))` on a `(H, W, 3)` input produces 448 trainable parameters in `model.summary()`.

**Q5. What are the "weights" in a convolutional layer?**
> A: The kernel values ARE the weights. Each element of the `(k, k, C_in)` kernel tensor is a learnable weight, just like entries in an MLP weight matrix. During training, backpropagation computes the gradient of the loss with respect to each kernel value, and gradient descent updates them. The bias term (one per filter) is also a learnable weight. Everything about training is identical to an MLP — the only difference is that these weights are shared across all spatial positions (weight sharing).

**Q6. What is Global Average Pooling (GAP) and what shape does it produce?**
> A: GAP takes the spatial average of each feature map. Input shape `(H, W, C)` → for each of the C channels, average all H×W values → one number per channel. Output shape: `(C,)`. It's a parameter-free operation that collapses the spatial dimensions entirely. Compared to Flatten, GAP produces a much smaller vector (C instead of H×W×C) and acts as a natural regularizer.

---

## Intermediate

**Q7. In a two-layer CNN, what is the depth of the kernels in the second layer?**
> A: The depth of Layer 2's kernels equals the number of filters in Layer 1 (the output depth of Layer 1). If Layer 1 has 16 filters and produces output of shape `(H', W', 16)`, then Layer 2's kernels must each be `(k, k, 16)`. This is because the second layer takes the entire 16-channel feature volume as input and must process all 16 channels simultaneously. Generally: kernel depth at layer N = number of filters at layer N−1.

**Q8. How is training a CNN different from training an MLP?**
> A: The training procedure is **identical**: forward pass → compute loss → backpropagation → gradient descent update. The difference is only in the architecture: MLPs use fully-connected layers (each neuron connects to all inputs), while CNNs use locally-connected convolutional layers (each neuron connects only to a local patch). This locality means CNNs have far fewer parameters and exploit spatial structure. The kernel values are updated exactly like MLP weights via backpropagation through the conv operation.

**Q9. Calculate the parameter count for this architecture on a 100×100×3 input:**
> Layer 1: Conv2D(16, 3×3) → Layer 2: Conv2D(32, 3×3) → Layer 3: Conv2D(64, 3×3)
> A:
> - Layer 1: 16 × (3×3×3 + 1) = 16 × 28 = **448**
> - Layer 2: 32 × (3×3×16 + 1) = 32 × 145 = **4,640**
> - Layer 3: 64 × (3×3×32 + 1) = 64 × 289 = **18,496**
> - Total conv params: 448 + 4,640 + 18,496 = **23,584**
> Key insight: parameters grow layer by layer because each deeper layer's kernels are deeper (more channels to cover).

**Q10. Why does a deeper Conv layer have more parameters per filter than a shallower one, even if the kernel spatial size stays at 3×3?**
> A: Because the kernel depth grows with depth. Layer 1 has depth 3 (RGB). Layer 2 has depth = Layer 1's num_filters. Each additional filter in Layer 1 adds `k×k` more weights to every kernel in Layer 2. This "parameter pyramid" is one reason why reducing the number of filters in early layers is the most effective way to make a network compact — it reduces the kernel depth for all subsequent layers.

**Q11. Why is CNN Explainer a useful tool for understanding CNNs?**
> A: CNN Explainer runs a trained CNN in the browser and lets you interactively see: (1) the actual learned kernel values in the first layer — which look like Sobel-style edge detectors and colour-selective filters; (2) the feature maps produced at each layer — how the same image looks through different kernels; (3) how activation (ReLU) zeros out negative responses; (4) how the feature vector flows through the final classifier. It makes the abstract operations (multiplication by kernel weights, pooling, flattening) concrete and visible. The first-layer kernels particularly support the Hubel & Wiesel connection from Lecture 1.

**Q12. A Conv2D layer has 32 filters, each 5×5, on a 64-channel input. How many parameters does it have?**
> A: `32 × (5×5×64 + 1) = 32 × (1600 + 1) = 32 × 1601 = **51,232**`. Note that even a single layer with large kernels and many channels can have tens of thousands of parameters. This is why modern architectures use 3×3 kernels almost exclusively — they are more parameter-efficient while two stacked 3×3s have the same receptive field as one 5×5.

**Q13. What is the difference between "channels" in the input image and "filters" (kernels) in the output?**
> A: Input channels are the existing depth dimensions of the data — 3 for RGB, more for subsequent feature maps. Filters are the kernels being applied — their number determines the output depth. The relationship: each filter has depth = input channels (to match the input), and the number of filters determines how many output channels there are. Input channels → consumed by kernel depth. Output channels = number of filters applied.

---

## Advanced / Tricky

**Q14. Two networks: Network A has one conv layer with 64 filters (3×3). Network B has two conv layers each with 32 filters (3×3). Both take a 3-channel input. Which has more parameters?**
> A:
> - Network A: 64 × (3×3×3 + 1) = 64 × 28 = **1,792**
> - Network B Layer 1: 32 × (3×3×3 + 1) = 32 × 28 = **896**
> - Network B Layer 2: 32 × (3×3×32 + 1) = 32 × 289 = **9,248**
> - Network B total: 896 + 9,248 = **10,144**
> Network B has ~5.7× more parameters even though both produce 64-channel output. This counterintuitive result shows that going deeper (more layers, fewer filters per layer) quickly increases parameter count because the second layer's kernels have to be deeper. However, Network B has a larger receptive field (5×5 vs 3×3) and two ReLU activations, making it more powerful despite the extra parameters.

**Q15. Why does parameter count not depend on the spatial size of the input image (H, W)?**
> A: A 3×3×3 kernel has 27 weights regardless of whether the input is 100×100×3 or 1000×1000×3. The kernel slides over more positions on a larger image (more multiplications during inference), but the weights themselves don't change. Parameter count depends only on: kernel size, input channels, number of filters. This is fundamentally different from an MLP, where a 100×100 input has 10,000 connections per neuron but a 1000×1000 input has 1,000,000 connections per neuron.

**Q16. How would you implement RGB convolution using `np.einsum` in one line?**
> A: For one kernel at position (i,j):
> ```python
> output[i, j] = np.einsum('hwc,hwc->', patch, kernel)
> ```
> The subscript `hwc,hwc->` means: multiply element-wise across height (h), width (w), and channel (c) dimensions, then sum all results into a scalar (indicated by the `->` with no output indices). This is mathematically equivalent to `np.sum(patch * kernel)` but uses the Einstein summation convention, which generalises to more complex tensor contractions.

**Q17. What happens to a CNN if you feed it a 4-channel (RGBA) image instead of 3-channel (RGB)?**
> A: The first conv layer's kernel depth must match the input depth. If you built and trained the network on 3-channel input, the kernels are `(k, k, 3)`. Feeding a 4-channel image would fail immediately — the dimensions don't match. You would need to: (a) drop the alpha channel before feeding the image, (b) rebuild the first layer with `in_channels=4` (PyTorch) / adjust `input_shape=(H, W, 4)` in Keras, or (c) use a preprocessing step that converts RGBA to RGB via alpha compositing. In OpenCV, PNG images loaded with `cv2.imread()` always discard the alpha channel and return 3 channels even for RGBA PNGs.

---

## Common Misconceptions

**Q18. "Each kernel in a conv layer has its own bias, one per spatial output position." True or false?**
> A: False. There is ONE bias value per kernel (per filter), not one per output position. This bias is added to every output position — the same scalar is added to every element of the feature map produced by that filter. This is consistent with the MLP analogy: one bias per neuron/output unit. So a Conv2D layer with N filters has exactly N bias parameters. The total parameters per layer = N × (k×k×C_in + 1), where the `+1` is that one bias per filter.

**Q19. "Global Average Pooling and Flatten both produce feature vectors, so they're equivalent." True or false?**
> A: False. They produce feature vectors of completely different sizes. Flatten on a `(7, 7, 512)` feature map produces a 25,088-dimensional vector; GAP produces a 512-dimensional vector. Each element of the GAP vector is the spatial average of one entire feature map, while each element of the Flatten vector corresponds to one specific spatial location in one feature map. GAP loses spatial information entirely but produces a compact, interpretable vector. Flatten preserves all spatial information but requires a large Dense layer afterward and is prone to overfitting on small datasets.

**Q20. "For a self-driving car, grayscale input is sufficient because edges are all you need for detection." True or false?**
> A: False. Colour carries critical semantic information that cannot be recovered from intensity alone. A red traffic light and a green traffic light have the same circular shape and similar intensity — grayscale cannot distinguish them. Brake lights (red), lane markings (white/yellow), road surface (grey), and pedestrian clothing all rely on colour for reliable discrimination. Additionally, nighttime scenes with headlights and neon signs create colour patterns that grayscale conflates. Modern self-driving systems always process full-colour input. The RGB kernels in the first conv layer explicitly learn colour-selective filters — a grayscale system simply cannot learn these.
