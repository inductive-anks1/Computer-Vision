# Lecture 7 — Interview Questions: LeNet, AlexNet, Bias, Architecture History

---

## Foundational (asked at all levels)

**1. Q: What is the role of bias in a convolutional layer? How many bias values does a Conv2D(32, 3×3) layer have?**
A: Bias shifts the activation threshold — it allows a neuron to activate even when all inputs are zero, decoupling the decision boundary from the origin. Each filter has one bias value, so Conv2D(32) has exactly 32 biases. The bias adds 32 parameters regardless of kernel size or input channels: total params = N × (k×k×C_in + 1), where +1 is the bias per filter.

**2. Q: What is the total parameter count of LeNet-5? Walk through the calculation.**
A: C1: 6×(25×1+1)=156; S2: 0; C3: 16×(25×6+1)=2,416; S4: 0; C5: 120×(25×16+1)=48,120; F6: 120×84+84=10,164; Out: 84×10+10=850. Total ≈ 61,706 parameters. A modern smartphone has billions of transistors — LeNet has fewer parameters than a phone book has entries.

**3. Q: What were AlexNet's 5 key innovations over LeNet?**
A: (1) ReLU instead of tanh/sigmoid — prevents vanishing gradients, 6× faster training. (2) Dropout (0.5) after FC layers — regularization, prevents overfitting on 1.2M images. (3) GPU training (2× GTX 580) — made training feasible at this scale. (4) Data augmentation (random crops + PCA colour) — increased effective dataset size. (5) Local Response Normalization (LRN) — lateral inhibition between adjacent channels (later abandoned).

**4. Q: Why did AlexNet use 11×11 kernels in the first layer? Would you use them today?**
A: AlexNet was designed for 224×224 inputs. An 11×11 kernel with stride=4 captures large-scale texture patterns efficiently and quickly reduces spatial dimensions (224→55 in one step). Today, VGGNet (2014) showed that stacking two 3×3 convolutions has the same receptive field as one 5×5 with fewer parameters and more non-linearities. Modern architectures use only 3×3 (or 1×1) kernels. The 11×11 kernel was a pragmatic choice driven by the need to reduce a 224×224 input quickly with limited GPU memory.

**5. Q: What is the ILSVRC top-5 error and why is it used instead of top-1?**
A: Top-5 error: the correct class is NOT in the model's 5 most confident predictions. ILSVRC has 1,000 classes with many very similar categories (118 dog breeds). A model predicting "Golden Retriever" for a "Labrador" image is making a reasonable mistake. Top-5 forgives boundary-case errors between visually similar categories. Top-1 error is also reported but top-5 was the official competition metric.

**6. Q: In LeNet, why does C5 produce a (1,1,120) output? Is it a Conv layer or a Dense layer?**
A: The input to C5 is (5,5,16). With a 5×5 kernel and no padding, the spatial output is 5-5+1=1. So C5 produces (1,1,120). This is mathematically equivalent to a Dense(120) layer — each output neuron is connected to all 5×5×16=400 input values, just like a fully-connected layer. The distinction is historical: LeCun called it a Conv layer because it uses the same weight-sharing formalism, but it has no spatial extent.

**7. Q: When would you set `use_bias=False` in a Conv2D layer?**
A: When BatchNormalization immediately follows the Conv2D layer. BatchNorm has its own learnable shift parameter (β) that acts identically to a bias — adding both introduces redundant parameters with no benefit. Modern architectures (ResNet, EfficientNet) always set `use_bias=False` before BatchNorm. The rule: `Conv2D(use_bias=False) → BatchNorm → ReLU`.

---

## Intermediate (2-3 YOE level)

**8. Q: AlexNet has ~60M parameters while GoogLeNet (2014) has ~6.8M but achieves better ImageNet accuracy. How?**
A: GoogLeNet introduced the Inception module — parallel convolutions with different kernel sizes (1×1, 3×3, 5×5) applied to the same input, whose outputs are concatenated. Critically, 1×1 "bottleneck" convolutions reduce channel depth before the expensive 3×3 and 5×5 convolutions, dramatically reducing computation. GoogLeNet also uses GlobalAveragePooling instead of Flatten+Dense, eliminating the 37M-parameter FC6 layer that dominates AlexNet's count.

**9. Q: Why does AlexNet's FC6 layer have 37.7M parameters — more than the entire convolutional stack?**
A: After 5 conv blocks, AlexNet has a (6,6,256) feature map. Flattening gives 9,216 values. FC6 with 4,096 neurons requires 9,216 × 4,096 + 4,096 = 37,752,832 parameters. Dense layers scale quadratically with input size — any large spatial feature map creates a parameter explosion. This is why GAP (introduced in Network in Network, 2013, popularized in GoogLeNet) replaced Flatten in all subsequent architectures — it averages spatial positions, reducing (6,6,256) to 256, making the FC layer tiny.

**10. Q: AlexNet uses MaxPooling while LeNet uses AveragePooling. What is the practical difference?**
A: MaxPool retains only the maximum activation in each window — it preserves the presence of the strongest feature. AvgPool takes the mean — it preserves average feature intensity. MaxPool dominates empirically in classification tasks: a feature is present if it fires anywhere in the pooling window, and MaxPool captures this presence-detection behavior. AvgPool became relevant again in GlobalAveragePooling (the final pooling step in modern architectures), where you want the average activation across the entire spatial extent.

**11. Q: What does tf.data.AUTOTUNE do and why is it better than setting a fixed number?**
A: `AUTOTUNE` dynamically adjusts the number of parallel workers for `.map()` and the buffer size for `.prefetch()` based on measured runtime performance. A fixed `num_parallel_calls=4` may be optimal on a 4-core CPU but suboptimal on an 8-core machine (underutilized) or a 2-core machine (thrashing). AUTOTUNE profiles your pipeline's actual bottleneck and tuned it to keep the GPU fully fed. Always use AUTOTUNE in production pipelines.

**12. Q: What is Local Response Normalization and why was it abandoned?**
A: LRN normalizes each activation relative to nearby activations in adjacent channels: `b_i = a_i / (k + α × Σ a_j²)^β`. Inspired by lateral inhibition in the visual cortex. AlexNet reported it improved top-1 accuracy by 1.4%. VGGNet (2014) ablated it and found no improvement in their architecture. BatchNormalization (2015) superseded all previous normalization techniques because it normalizes over the batch dimension, is much more powerful, and acts as a regularizer. LRN is now only seen in AlexNet implementations for historical fidelity.

**13. Q: Why does the architecture timeline go LeNet (1998) → AlexNet (2012) — what happened in between?**
A: Three bottlenecks: (1) **Data:** ImageNet didn't exist until 2010. Earlier datasets (MNIST, CIFAR) were too small for deep networks to outperform shallow methods. (2) **Compute:** GPUs weren't programmable for ML until CUDA (2007); sufficiently powerful GPUs came ~2010. (3) **Algorithms:** The vanishing gradient problem wasn't well understood; ReLU wasn't the standard until 2011; effective regularization (dropout) wasn't published until 2012. All three converged in 2012.

**14. Q: What is the receptive field of a neuron in AlexNet's Conv3 output relative to the original 224×224 input?**
A: Work backwards through the pooling layers: Conv3 input is (13,13,256), came from Conv2+MaxPool. MaxPool(3×3, s=2) maps a (3,3) region to 1 output; Conv2(5×5) covers 5×5; first MaxPool(3×3, s=2) covers 3×3; Conv1(11×11, s=4) covers 11×11. The receptive field grows multiplicatively: roughly 11 + 2×(3-1)×4 + 2×(5-1)×(stride_product) — exact calculation gives RF ≈ 195×195 for Conv3. Nearly the full 224×224 input. Deep neurons "see" almost the entire image.

---

## Advanced / Tricky

**15. Q: AlexNet was originally trained on two GPUs with "cross-GPU" communication. How was this handled?**
A: AlexNet split filters across two GPUs: GPU1 had 48 filters in Conv1, GPU2 had the other 48. In most layers, each GPU's filters only see the feature maps on their own GPU. But in Conv3 and the FC layers, the GPUs cross-communicate — each GPU sees all feature maps from the previous layer. This was implemented manually in CUDA. Modern multi-GPU training (tf.distribute, PyTorch DDP) does this automatically via gradient aggregation, not filter splitting.

**16. Q: If you remove the Dropout layers from AlexNet and train on a small dataset, what would you expect to happen?**
A: Severe overfitting. AlexNet's FC layers have 37M + 16M + 4M = ~58M parameters just in the FC stack. Without dropout, these layers can memorize the training set perfectly. Training accuracy would approach 100% while validation accuracy would stall at 50–60% or worse. The paper explicitly states that removing dropout "substantially increases overfitting."

**17. Q: Why did LeCun choose 84 neurons for the F6 layer of LeNet-5?**
A: Historical reason: 84 corresponds to the number of bits needed to encode a character in a 7×12 pixel font map used by the "Haffner" coding scheme — a precursor to ASCII representation for document understanding. The network was designed to classify not just digits but characters, and 84 gives enough capacity to store a bitmap representation of each character. This number has no mathematical significance for modern usage.

**18. Q: What is the difference between overlapping pooling (used in AlexNet) and non-overlapping pooling (used in LeNet)?**
A: Non-overlapping: pool_size = stride. MaxPool(2×2, stride=2) — each input position contributes to exactly one output. Overlapping: stride < pool_size. AlexNet uses MaxPool(3×3, stride=2) — adjacent pool windows overlap by 1 pixel. AlexNet reported this reduced top-1 error by 0.4% and top-5 error by 0.3%, attributing it to making the model slightly harder to overfit. Modern architectures don't use overlapping pooling — the improvement was marginal and adds complexity.

**19. Q: In the AlexNet paper, the authors say dropout "roughly doubles the iterations required to converge." Why?**
A: During training with dropout, effectively only 50% of neurons are active per forward pass (different neurons each time). This means each gradient update is computed on a noisier, incomplete network. The effective model being updated is half as large. More iterations are needed because: (a) each update is noisier (high variance), (b) the model cannot co-adapt neurons (which would be fast but fragile), and (c) each neuron must learn to be useful alone rather than relying on co-activating partners. The extra training time is worth the regularization benefit.

---

## Common Misconceptions

**20. Q: "AlexNet was the first CNN ever trained on ImageNet." Is this true?**
A: No. ILSVRC 2010 and 2011 also had CNN-based approaches (e.g., Sparse SIFT models with shallow neural components). The 2011 winner used a shallow model achieving 25.8% top-5 error. AlexNet's contribution wasn't "first CNN on ImageNet" — it was the first deep CNN (8 layers) trained end-to-end with GPU computation, ReLU, dropout, and data augmentation all combined. The 10+ percentage point improvement demonstrated that DEPTH mattered, not just CNN structure.
