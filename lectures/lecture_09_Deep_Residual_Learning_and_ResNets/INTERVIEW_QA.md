# Lecture 9 — Interview Questions: Deep Residual Learning and ResNets

---

## Foundational (asked at all levels)

**1. Q: What is the degradation problem in plain networks?**
A: As plain networks get deeper, both training and test error increase — the opposite of what you'd expect. A 56-layer plain network has higher training error than a 20-layer network even after thousands of epochs. This is NOT overfitting (overfitting would show low training error, high test error). It is a fundamental optimization failure: deeper networks are harder to train because gradients vanish before reaching early layers.

**2. Q: What is a residual connection and why is it called "residual"?**
A: A residual connection is a skip path that adds the input `x` directly to the output of a stack of layers: `output = F(x) + x`. It is called "residual" because the layers inside the block learn `F(x) = H(x) - x` — the difference (residual) between the desired mapping and the identity. If the optimal mapping is near-identity, `F(x) ≈ 0` is much easier to learn than `H(x) = x` from scratch.

**3. Q: Write the output formula for a residual block.**
A: `output = F(x, {Wᵢ}) + x`, where `F` is the transformation applied by the conv layers and `x` is the input carried by the skip connection. The `+` is element-wise addition. For the basic block: `F(x) = W₂ · ReLU(BN(W₁ · x))`. For the output to be valid, `F(x)` and `x` must have the same shape.

**4. Q: What is the difference between an identity shortcut and a projection shortcut?**
A: Identity shortcut: when input and output have the same spatial dimensions and channel depth, `x` is added directly with no transformation. Projection shortcut: when dimensions differ (e.g., channel count doubles and spatial size halves between stages), a 1×1 conv with stride=2 is applied to `x` on the shortcut path to match the dimensions. The 1×1 conv simultaneously adjusts channel count (via number of filters) and spatial size (via stride).

**5. Q: Why does the bottleneck block use 1×1 → 3×3 → 1×1 instead of 3×3 → 3×3?**
A: The 1×1 "bottleneck" conv reduces channel depth before the expensive 3×3 conv. For a block with input depth 256 and bottleneck width 64: the 3×3 conv operates on 64 channels instead of 256, reducing parameters from 2×(3×3×256×256)=1.18M to 1×1×256×64 + 3×3×64×64 + 1×1×64×256 = 70K — 17× fewer parameters. This enables much deeper networks (50–152 layers) within a reasonable parameter budget.

**6. Q: How does ResNet solve the vanishing gradient problem?**
A: The skip connection creates an additional gradient pathway. Via chain rule: `∂L/∂x = ∂L/∂output × (∂F(x)/∂x + 1)`. The `+1` comes from the identity shortcut — the gradient is always at least `∂L/∂output` regardless of what the conv layers do. This direct gradient path ensures that even the first layers of a 152-layer network receive meaningful gradient signals. Plain networks only have the conv path; ResNets have both conv + identity paths.

**7. Q: What does ReLU(ReLU(x)) equal and why does this matter for skip connections?**
A: `ReLU(ReLU(x)) = ReLU(x)`. For `x > 0`: `ReLU(x) = x`, `ReLU(ReLU(x)) = ReLU(x) = x`. For `x ≤ 0`: `ReLU(x) = 0`, `ReLU(ReLU(x)) = ReLU(0) = 0`. This idempotency means applying ReLU twice doesn't destroy information — the positive values pass through unchanged, zero values stay zero. This matters because when the skip path carries a post-ReLU activation and the block output applies another ReLU, no information is doubly lost.

---

## Intermediate (2-3 YOE level)

**8. Q: ResNet-50 has ~25M parameters, ResNet-152 has ~60M, and VGGNet-16 has ~138M. Yet ResNet-152 outperforms VGGNet by 2.6% top-5. How does ResNet achieve more with fewer parameters?**
A: Two reasons. (1) ResNet uses GAP instead of Flatten+Dense — VGGNet's 123M parameters are in FC layers with no representational advantage. ResNet's conv features are richer because the network is much deeper. (2) Residual connections enable truly deep learning — VGGNet's 16 layers don't effectively optimize all layers due to gradient issues. ResNet-152's 152 layers all learn meaningfully because gradients flow through skip paths. Depth × efficient architecture beats shallow × large FC layers.

**9. Q: In ResNet's bottleneck block, `filters=64` but the output has 256 channels. Explain why.**
A: The bottleneck block expands by a factor of 4. The three convs are: `Conv(64, 1×1)` → 64 channels, `Conv(64, 3×3)` → 64 channels, `Conv(64×4=256, 1×1)` → 256 channels. The final 1×1 conv restores the full channel depth (256). The shortcut must also produce 256 channels — if the input already has 256, identity shortcut works; if not, a 1×1 projection conv with 256 filters is applied. This 4× expansion is consistent across all ResNet-50/101/152 stages.

**10. Q: What happens to skip connections when using stride=2 (downsampling) within a residual block?**
A: Stride=2 reduces spatial dimensions by half in the conv path. The shortcut path must also reduce spatial dimensions to match. The projection shortcut applies a 1×1 conv with stride=2 to the shortcut path. For example: input (56,56,64) → conv path (28,28,256) → shortcut path: 1×1 conv (256 filters, stride=2) gives (28,28,256). Both paths produce (28,28,256) so element-wise addition works.

**11. Q: Why does ResNet use `use_bias=False` in all Conv2D layers?**
A: BatchNormalization follows every Conv2D. BN has a learnable bias (β) that adds a per-channel shift to the normalized output. The convolutional bias (b in `Wx + b`) would be subtracted out during BN normalization, making it redundant. Using `use_bias=False` removes this unnecessary parameter, slightly reducing model size and preventing redundant parameters that add noise to the optimization.

**12. Q: The paper offers three shortcut options (A: zero-padding, B: projection for downsample only, C: all projections). Option B performed best. Why not always use projections (Option C)?**
A: Option C applies 1×1 projection convs even when identity shortcuts would work (same dimensions). Extra projections add parameters that must be trained, introduce more gradient paths that don't always help, and slightly increase inference time. The paper found that the extra parameters from projections in same-dimension cases added no accuracy benefit — the identity shortcut is already optimal when dimensions match. "If it ain't broke, don't fix it."

**13. Q: What is the "ensemble" interpretation of residual networks?**
A: Veit et al. (2016) showed that a ResNet with N residual blocks can be "unrolled" into a sum of 2^N paths of different lengths — from the very shallow path (skip all blocks) to the deepest path (through all blocks). At inference, the network implicitly combines predictions from all these paths, acting like an ensemble of shallow and deep networks. This interpretation explains why ResNets are robust: removing a few residual blocks doesn't collapse performance because the ensemble simply loses a few members.

**14. Q: ResNet-34 has 21M parameters and VGGNet-16 has 138M. How does ResNet-34 achieve fewer parameters with more layers?**
A: VGGNet has 3 FC layers (Dense(4096), Dense(4096), Dense(1000)) totaling ~123M parameters. ResNet-34 replaces all FC layers with a single GlobalAveragePooling2D followed by Dense(1000) — a fraction of VGGNet's FC cost. ResNet's conv layers use only 3×3 kernels with no early large kernels (except the first 7×7 layer). The residual connections allow more layers without needing wider layers (more filters per layer), keeping parameter count low per layer.

---

## Advanced / Tricky

**15. Q: You add a residual connection to a plain network but performance doesn't improve. List 3 possible reasons.**
A: (1) Learning rate too high for the shortcut-based optimization — ResNets converge at lower LR than plain networks because the gradient is already amplified by the identity path. (2) Projection shortcuts not implemented correctly — if dimensions don't match and you use identity (wrong), the Add() will fail or produce garbage. (3) Dataset too small — skip connections prevent overfitting via implicit regularization; with only 100 images, even plain networks don't degrade much and ResNets won't show improvement.

**16. Q: Can you use residual connections in a recurrent network (RNN/LSTM)? What would it look like?**
A: Yes — this is called "highway networks" (Srivastava 2015) or simply adding skip connections across LSTM timesteps. The formula becomes `h_t = F(h_{t-1}, x_t) + h_{t-1}`, where `h_{t-1}` is carried forward directly. In practice, this is used in transformer architectures (every attention block has a residual connection: `output = LayerNorm(x + Attention(x))`). For self-driving, temporal residual connections could carry feature vectors from frame t-1 forward to frame t, allowing the model to "remember" recent context without full recurrence.

**17. Q: Explain why the ResNet paper uses Figure 1 to argue that the degradation problem is NOT caused by overfitting.**
A: Overfitting means low training error, high test error (model memorizes training data but doesn't generalize). In Figure 1, the 56-layer plain network has HIGHER training error than the 20-layer plain network. If it were overfitting, training error would be lower (the model would overfit the training data perfectly). Higher training error means the deeper network is literally worse at fitting the training set — an optimization failure, not a generalization failure. This rules out overfitting as the cause and points to gradient vanishing as the culprit.

**18. Q: How would you implement a ResNet for 1D time-series data (e.g., accelerometer readings from a self-driving car)?**
A: Replace Conv2D with Conv1D throughout. Basic block becomes: `Conv1D(C, 3, same) → BN → ReLU → Conv1D(C, 3, same) → BN → Add(identity) → ReLU`. For accelerometer data (3 axes × T timesteps): input shape `(T, 3)`. This architecture is used in HAR (Human Activity Recognition) and vehicle dynamics classification. The skip connections help because long sequences suffer from the same vanishing gradient problem as deep networks.

**19. Q: ResNet-50 has 25M parameters. ResNet-101 has 44M. But ResNet-101 only improves top-5 error by 0.66% (6.71% → 6.05%). Is it worth the extra parameters for self-driving?**
A: Depends on the deployment constraint. For a safety-critical system where an extra 0.66% accuracy means fewer missed pedestrians, YES. For an embedded system (Nvidia Jetson, 1ms budget), NO — the inference time roughly doubles with ResNet-101. The practical answer for self-driving: use ResNet-50 as the backbone with knowledge distillation to compress it to a smaller student network, preserving most of the accuracy at a fraction of the compute. ResNet-101 is useful for offline analysis (flagging difficult scenarios) not for real-time inference.

---

## Common Misconceptions

**20. Q: "Residual connections always improve accuracy." Is this true?**
A: Not always. Residual connections solve the degradation problem — they prevent deeper networks from performing WORSE than shallower ones. If your network is shallow enough that degradation isn't occurring (e.g., 5–10 layers), adding residual connections may not improve accuracy and adds architectural complexity. Residual connections also assume element-wise addition, requiring same-shape tensors — if your architecture has variable spatial sizes across a block, you need projection shortcuts everywhere (adding parameters). For very small datasets (<500 samples), the regularization from residual connections may actually hurt by making the network too flexible.
