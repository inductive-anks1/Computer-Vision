# Lecture 3: Padding, Strides & Pooling
### Interview Questions (~20 High-Probability Questions)

---

## Foundational (asked at all levels)

**Q1. What is padding in a CNN and why is it used?**
> A: Padding adds extra rows and columns (usually zeros) around the input before applying a convolution. It solves two problems: (1) without padding, every convolution layer shrinks spatial dimensions — deep networks would collapse to zero resolution; (2) border pixels are underrepresented because the kernel passes over them fewer times than central pixels. The most common choice is "same" padding: add `(k−1)/2` pixels on each side so the output size equals the input size (for stride=1).

**Q2. What is the output size of a convolution with padding p and stride s?**
> A: `floor((n + 2p − k) / s) + 1`. For "same" padding with stride=1: `p = (k−1)/2`, so output = `floor((n + k − 1 − k) / 1) + 1 = n`. For no padding (p=0) and stride=1: `n − k + 1`. For no padding and stride=2: `floor((n − k) / 2) + 1`.

**Q3. What is the difference between "valid" and "same" padding?**
> A: Valid padding = no padding at all; the output is strictly smaller than the input by `k−1` in each dimension. Same padding adds `(k−1)/2` zeros on each side so the output spatial size matches the input (for stride=1). "Same" is named because the output dimensions are the same as the input. In PyTorch: `padding=0` (valid) vs `padding=1` for a 3×3 kernel (same). In Keras/TF: `padding='valid'` vs `padding='same'`.

**Q4. What does stride control in a convolution?**
> A: Stride is the step size by which the kernel moves across the image. Stride=1: kernel moves one pixel at a time, dense output. Stride=2: kernel jumps two pixels, output is roughly half the spatial size. Stride reduces the output size and reduces the number of operations. A stride=2 convolution downsamples the feature map, achieving similar spatial compression to a 2×2 max pool.

**Q5. What is max pooling and why does it provide translation invariance?**
> A: Max pooling slides a window (usually 2×2) over the feature map and keeps only the maximum value in each window. It provides translation invariance because it asks "was this feature activated anywhere in this neighbourhood?" — not "was it activated at exactly this pixel?" If a feature shifts by 1 pixel, the max of the neighbourhood is unchanged. This lets the network recognise objects regardless of small positional shifts.

**Q6. What is the biological analogue of max pooling?**
> A: Complex cells in V1 (discovered by Hubel & Wiesel). Simple cells fire only when an oriented edge appears at a specific retinal location. Complex cells fire whenever an oriented edge appears anywhere within a larger region — they are spatially invariant over a local neighbourhood. Max pooling implements exactly this: it fires (outputs a large value) whenever a feature is detected anywhere in its pooling window, regardless of exact position.

---

## Intermediate

**Q7. Why do modern architectures like ResNet use strided convolutions instead of max pooling?**
> A: A strided convolution is a learned downsampling operation — the network learns what information to preserve when reducing spatial resolution. Max pooling is a fixed rule (always take the maximum) — no parameters are learned. Springenberg et al. 2014 showed that replacing max pooling with stride=2 convolutions produces comparable or better accuracy. The added benefit: fewer hand-designed components in the architecture, and the network can learn the optimal downsampling strategy for the task.

**Q8. What is Global Average Pooling and why is it used instead of flatten + FC?**
> A: Global Average Pooling (GAP) takes a feature map of shape `(H, W, C)` and computes the average over `H×W` for each of the `C` channels, producing a `(C,)` vector. Benefits over flatten+FC: (1) No large parameter matrix — if you flatten a `7×7×512` feature map and connect to 4096 neurons, that's 7×7×512×4096 = 102M parameters. GAP produces 512 values with 0 additional parameters. (2) Acts as a regulariser — each channel's average response must represent a concept cleanly. (3) More interpretable — GAP + softmax enables Class Activation Maps (CAM) for visualising what the network "looks at."

**Q9. Two 3×3 convolutions vs one 5×5 convolution — what are the trade-offs?**
> A: Both have the same effective receptive field (a 5×5 region of the input). But for C input and C output channels: one 5×5 layer has `5×5×C×C = 25C²` parameters; two 3×3 layers have `2×(3×3×C×C) = 18C²` parameters — 28% fewer. Additionally, two layers means two ReLU activations, introducing more non-linearity. This is why VGGNet uses all 3×3 kernels instead of larger ones: deeper is better than wider, and stacking 3×3s is more parameter-efficient than using 5×5 or 7×7 kernels.

**Q10. What is the effective receptive field after stacking N conv layers (3×3, stride=1, no pooling)?**
> A: After N layers, the receptive field is `(2N + 1) × (2N + 1)`. Each added layer expands the receptive field by 2 in each direction. After 1 layer: 3×3. After 5 layers: 11×11. After 10 layers: 21×21. Pooling and strides accelerate this growth — a 2×2 max pool doubles the effective receptive field step size for all subsequent layers.

**Q11. You have a feature map of shape (7, 7, 512). What are the output shapes after (a) flatten, (b) Global Average Pooling?**
> A: (a) Flatten → `(7×7×512,)` = `(25088,)`. (b) Global Average Pooling → `(512,)`. The flatten output has 25,088 values, each tied to a specific spatial location. The GAP output has 512 values, each representing the average activation of one filter over the entire spatial extent.

**Q12. Why does "same" padding use `(k−1)/2` — where does this formula come from?**
> A: For the output to equal the input size (stride=1): `(n + 2p − k) / 1 + 1 = n`. Solving for p: `n + 2p − k + 1 = n` → `2p = k − 1` → `p = (k−1)/2`. For k=3: p=1. For k=5: p=2. For k=7: p=3. Note this only works for odd kernel sizes — even kernel sizes produce a non-integer `p`, which is why standard CNNs almost always use odd-sized kernels (1, 3, 5, 7).

**Q13. What is the difference between max pooling and average pooling in terms of what information they discard?**
> A: Max pooling discards position information (where within the pool window the maximum occurred) and discards all non-maximum values. Average pooling discards the distribution of values (high-amplitude peaks are diluted). Max pooling is better for detecting whether a feature was present; average pooling is better for encoding the average level of activity. In practice, max pooling dominates in classification; average pooling is better for texture features and in Global Average Pooling layers.

---

## Advanced / Tricky

**Q14. Can you explain how the feature vector produced by a CNN is analogous to a word embedding?**
> A: Both are dense real-valued vectors that encode semantic meaning in a compressed representation. A word embedding (e.g., word2vec) maps a word to a 300-dim vector where similar words (cat/dog) are close in vector space and unrelated words (cat/democracy) are far apart. A CNN feature vector maps an image to an N-dim vector where similar images (two cats) are close and dissimilar images (cat/airplane) are far apart. Both embeddings support geometric operations: in word space, `king − man + woman ≈ queen`. In image space, interpolating between two feature vectors produces intermediate representations. This is the foundation of transfer learning: the embedding space learned on ImageNet generalises to other domains.

**Q15. What is dilated (atrous) convolution and how does it relate to receptive field growth?**
> A: Dilated convolution inserts gaps between kernel elements, effectively increasing the kernel's coverage without adding parameters or reducing resolution. A 3×3 kernel with dilation=2 covers a 5×5 region (with gaps), giving the same receptive field as a 5×5 kernel but with only 9 parameters. With dilation=4, it covers a 9×9 region. Used heavily in semantic segmentation (DeepLab) where large receptive fields are needed but spatial resolution must be preserved (pooling reduces resolution, which is harmful for pixel-level prediction).

**Q16. Why is zero padding potentially harmful for tasks that require precise localisation (e.g., segmentation)?**
> A: Zero padding introduces an artificial signal at the borders — the zeros look like a transition from "no information" to the actual image content, which can create edge artefacts. Some segmentation models use reflect padding instead (mirroring border pixels), which is more physically consistent. Additionally, zero padding can "leak" border position information — a network trained with zero padding can learn to detect where the image boundary is from the padding pattern, which is a spurious cue not related to the image content.

**Q17. In the output size formula, why is there a `floor()` operation?**
> A: The kernel must fit entirely within the padded image — it cannot overhang by a fraction. If the formula gives a non-integer, we round down (floor) to the last position where the kernel fits completely. For example: `(7 + 0 − 3) / 2 + 1 = 3` (exact). But `(8 + 0 − 3) / 2 + 1 = 3.5` → `floor(3.5) = 3`. Some frameworks have a `ceil_mode` flag that rounds up instead, fitting the kernel partially (padding the last position with zeros if needed). Mismatched `ceil_mode` assumptions are a common source of shape errors when porting architectures between frameworks.

---

## Common Misconceptions

**Q18. "Same padding always preserves the spatial dimensions." True or false?**
> A: Only true for stride=1. "Same" padding in Keras/TF adds just enough padding so the output size equals `ceil(n / s)`. For stride=2, same padding with a 3×3 kernel on a 6×6 input gives output size `ceil(6/2) = 3` — not 6. The word "same" refers to the relationship between input and output under the formula, not to absolute size preservation. Always compute the output size explicitly instead of assuming.

**Q19. "Max pooling is always better than average pooling for classification." True or false?**
> A: False. Max pooling outperforms average pooling for detecting localised features (edges, object parts) because it retains peak activations. But for tasks where global statistics matter — like texture recognition, background modelling, or the final aggregation layer (GAP) — average pooling is superior. Many architectures use both: max pooling in intermediate layers (for local feature detection) and global average pooling as the final aggregation before the classifier.

**Q20. "Increasing stride is equivalent to first running the full convolution (stride=1) and then downsampling the result." True or false?**
> A: False for strided convolution, but true for max/avg pooling applied after stride=1 convolution. With a strided convolution, the kernel literally skips positions — it never computes the values at skipped locations. This means it's NOT the same as computing a full dense convolution and then subsampling, because the skipped positions also affect how the kernel interacts with the input at neighbouring positions (via the gradient during training). The gradient signal from skipped positions is simply absent. In contrast, pooling applied after a stride=1 conv does first compute everything densely, then discards the non-max values.
