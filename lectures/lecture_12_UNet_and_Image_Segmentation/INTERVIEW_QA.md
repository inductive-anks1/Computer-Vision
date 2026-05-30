# Lecture 12 — Interview Questions: U-Net and Image Segmentation

---

## Foundational (asked at all levels)

**1. Q: What is the difference between classification and image segmentation?**
A: Classification outputs ONE label for the entire image — "this is a cat." Segmentation outputs ONE label per pixel — a mask of the same height and width as the input image indicating which class each pixel belongs to. Mathematically: classification produces an output of shape `(N,)` or `(1,)`; segmentation produces an output of shape `(H, W)` for integer labels or `(H, W, N)` for per-pixel class probabilities. Classification answers "what?"; segmentation answers "what AND where, pixel by pixel?"

**2. Q: What is a U-Net and why is it shaped like a U?**
A: U-Net is a fully convolutional encoder-decoder network designed for semantic segmentation. The encoder (left side of the U) downsamples via Conv + MaxPool, progressively extracting more abstract features. The decoder (right side) upsamples via Conv2DTranspose, progressively recovering spatial resolution. The horizontal arrows across the U are SKIP CONNECTIONS that copy encoder features to the matching decoder level. The shape resembles the letter U because of this contracting → bottleneck → expanding pattern with the symmetric horizontal connections at each level.

**3. Q: Why can't a traditional CNN (VGG, ResNet, Inception) be used for segmentation?**
A: Traditional CNNs end with a global pooling + FC layer that outputs a single class probability vector — they cannot produce per-pixel output. Additionally, their pooling layers destroy spatial information: by the final feature map, the image has been downsampled to e.g., 7×7 from an original 224×224, losing the spatial precision needed for pixel-level prediction. The solution is to (a) remove the FC head, (b) add a decoder that upsamples back to the input resolution, and (c) use skip connections to preserve fine spatial detail. This is exactly what U-Net does.

**4. Q: What is the purpose of skip connections in U-Net?**
A: Skip connections solve the spatial-detail-vs-semantic-understanding problem. The encoder's later layers have rich SEMANTIC understanding ("this region is a car") but no FINE SPATIAL DETAIL (where exactly are the car's edges?). The encoder's EARLY layers have fine spatial detail but no semantic understanding. Skip connections concatenate encoder features at each level with the matching decoder features, giving the decoder BOTH semantics (from the bottleneck path) AND spatial detail (from the skip path). Without skip connections, the decoder must reconstruct sharp object edges from the heavily downsampled bottleneck representation — producing blurry, imprecise masks.

**5. Q: How are U-Net's skip connections different from ResNet's?**
A: ResNet's skip connections are ADDITIVE: `output = F(x) + x`. Both paths produce tensors of the same shape; they're summed elementwise. U-Net's skip connections are CONCATENATIVE: `output = concat([F(x), x], axis=channels)`. The encoder skip features and decoder upsampled features are stacked along the channel dimension, doubling the channel count, and then a Conv 3×3 fuses them. Concatenation is more expressive than addition because the network LEARNS how to combine the two streams. ResNet's addition is cheaper and forces a shared representation.

**6. Q: What is the role of the bottleneck in U-Net?**
A: The bottleneck is the deepest layer at the center of the U — the smallest spatial dimensions, largest channel count (e.g., 28×28×1024 in the original paper). This is where the network has the maximum receptive field and most abstract semantic features. It's analogous to the embedding vector in a classification CNN — a compressed representation of the entire input. The decoder starts FROM this bottleneck and progressively upsamples back to input resolution, guided by the skip connections.

**7. Q: What loss function is used for multi-class segmentation?**
A: `sparse_categorical_crossentropy` (when targets are integer-encoded H×W masks) or `categorical_crossentropy` (when targets are one-hot encoded H×W×N masks). The loss is computed PER PIXEL (every pixel gets a softmax-N cross-entropy contribution) and then averaged across all pixels in the image. For binary segmentation: `binary_crossentropy` with sigmoid output. For class-imbalanced datasets: Dice loss or weighted cross-entropy. The output activation must be softmax (multi-class) or sigmoid (binary) — not raw logits, unless using `from_logits=True` in the loss.

---

## Intermediate (2-3 YOE level)

**8. Q: What is Intersection over Union (IoU) and how is it computed?**
A: IoU = |prediction ∩ ground_truth| / |prediction ∪ ground_truth|. For a binary mask: `IoU = TP / (TP + FP + FN)` where TP, FP, FN are computed per pixel. Range is [0, 1]: 0 = no overlap, 1 = perfect match. For multi-class segmentation, compute IoU per class then average → mean IoU (mIoU). IoU is preferred over pixel accuracy because pixel accuracy is inflated by majority-class dominance: if 95% of pixels are background, predicting "background" everywhere yields 95% pixel accuracy but 0% IoU on the foreground class. IoU directly measures segmentation quality.

**9. Q: Why does U-Net use 1×1 convolution as its final layer?**
A: The 1×1 conv changes ONLY the number of channels — it doesn't change spatial dimensions. After the last decoder upsampling, the feature map is `(H, W, 64)`. We need to produce `(H, W, n_classes)` outputs. A 1×1 conv with `n_classes` filters transforms the 64-channel feature map into an n_classes-channel output, one logit per pixel per class, which feeds into the softmax. It's the segmentation equivalent of the final Dense(n_classes) layer in classification — but per-pixel.

**10. Q: When training a U-Net for class-imbalanced segmentation (e.g., pedestrians = 1% of pixels), what techniques help?**
A: (1) **Weighted cross-entropy:** give the rare class a higher weight in the loss (proportional to inverse class frequency). (2) **Dice loss:** directly optimizes the overlap metric, which is class-imbalance-robust. (3) **Focal loss:** down-weights easy (correctly-classified) pixels and focuses learning on hard pixels. (4) **Data augmentation:** especially augmentations like random crop centered on pedestrian instances to oversample the minority class. (5) **Hard example mining:** during training, periodically select images where the model performs worst and over-represent them.

**11. Q: Why does the original U-Net paper use `padding='valid'` instead of `padding='same'`?**
A: Two reasons. (1) **Avoids boundary artifacts:** With `padding='same'`, zeros are added around the image boundary; convs near the boundary see these artificial zeros and produce unreliable features there. With valid padding, the network only outputs values for positions where the kernel is fully within the input. (2) **Used with overlap-tile strategy:** For large images, the paper tiles the input with overlapping regions, processes each tile, and stitches the outputs. Valid padding produces outputs only at "fully observed" positions, making this tiling clean. The trade-off: the output is smaller than the input (388×388 from 572×572), and encoder/decoder skip features must be center-cropped to match. Modern implementations use `same` padding for simplicity.

**12. Q: What does Conv2DTranspose do in the U-Net decoder?**
A: Conv2DTranspose is a LEARNABLE upsampling operation. In U-Net's decoder, each Conv2DTranspose with stride=2 doubles the spatial dimensions (e.g., 32×32 → 64×64) while typically halving the channel count (e.g., 512 → 256). It's the inverse operation of MaxPool — but instead of fixed pooling, it has learnable weights. The output is then concatenated with the corresponding encoder skip connection and processed by two Conv 3×3 layers. An alternative is `UpSampling2D(2) + Conv2D` which uses fixed interpolation followed by learnable conv; this avoids checkerboard artifacts but has slightly more parameters.

**13. Q: What's the difference between semantic segmentation and instance segmentation?**
A: **Semantic segmentation** labels each pixel with a CLASS — all pedestrians get the same "pedestrian" label, indistinguishable from each other. U-Net does semantic segmentation. **Instance segmentation** labels each pixel with a CLASS + INSTANCE ID — each pedestrian gets a unique mask. Mask R-CNN does instance segmentation. For self-driving: semantic segmentation is fine for "drivable area" detection (you don't care which pixel belongs to which road). Instance segmentation is needed for tracking ("which pedestrian is the same one we saw last frame?").

**14. Q: How do you handle different output resolutions when running inference at different input sizes?**
A: U-Net is FULLY CONVOLUTIONAL — it has no Dense layers — so it can in principle process any input size. In practice: (1) Train at a fixed resolution (e.g., 128×128 or 256×256) for batch consistency. (2) At inference, resize the input to the training resolution. (3) Resize the predicted mask back to the original image's resolution using NEAREST-NEIGHBOR interpolation (not bilinear) — bilinear interpolation would blend class labels (e.g., produce "0.5 road, 0.5 sidewalk") which is meaningless. Nearest-neighbor preserves integer class labels.

---

## Advanced / Tricky

**15. Q: A colleague says "I'll just resize all segmentation predictions with bilinear interpolation since it looks smoother." Why is this wrong?**
A: Class labels are categorical, not continuous. Bilinear interpolation between adjacent class IDs (e.g., "road=2" and "pedestrian=4") would produce a value like "3" — which means "vehicle" — at the boundary pixels, completely fabricating labels. This is meaningless and dangerous in self-driving (you'd "see" vehicles at pedestrian boundaries). For probability maps (before argmax), bilinear is fine since you're averaging continuous probabilities. For integer class maps (after argmax), always use nearest-neighbor. The correct order is: predict at training resolution → softmax probabilities → bilinear-resize the probabilities → argmax at original resolution. OR: predict → argmax → nearest-neighbor resize the integer mask.

**16. Q: What's the purpose of the "copy and crop" notation in the original U-Net paper, and why don't modern Keras implementations need to crop?**
A: With `padding='valid'`, every 3×3 conv reduces H and W by 2. Stacking convs without padding causes the encoder feature maps to be slightly LARGER than the upsampled decoder maps (e.g., encoder produces 64×64; up-conv produces 56×56). To concatenate, the encoder features must be CENTER-CROPPED from 64×64 to 56×56. This is the "crop" step. Modern Keras implementations use `padding='same'` throughout, which keeps encoder and decoder feature maps EXACTLY matched in (H, W) — no cropping needed, just concatenate directly. The paper's valid padding gives slightly more reliable boundary features at the cost of complexity.

**17. Q: For self-driving deployment, segmentation is computationally expensive. What 3 techniques would you use to make it real-time?**
A: (1) **Smaller input resolution:** Train at 256×256 instead of 1024×1024 — 16× fewer pixels, ~16× faster inference. Accept lower mask precision. (2) **Lightweight backbones:** Use MobileNetV2 or EfficientNet as encoder instead of a custom U-Net encoder. Pre-trained on ImageNet, much faster, often within 1-2% mIoU of larger models. (3) **Pruning and quantization:** Remove unused channels, convert to INT8. 4× memory reduction and 2-3× inference speedup with minimal accuracy loss. (4) Optionally: knowledge distillation from a large model to a small one. The combination delivers production-grade segmentation at 30+ fps on a Jetson Xavier.

**18. Q: You train a U-Net on Cityscapes (German cities) and deploy in India. Accuracy drops dramatically. What happened and how do you fix it?**
A: This is a DOMAIN SHIFT problem. The training distribution (clean German roads, standardized signs, specific car models) differs from the deployment distribution (different road materials, different signage, different vehicle types, different traffic patterns, sometimes unpaved roads). The encoder's feature extractor learns features specific to the training domain; they don't transfer cleanly. Fixes: (1) Collect a small amount of labeled Indian driving data and fine-tune the model. (2) Use domain adaptation techniques (CycleGAN to translate German images → Indian-style images for synthetic data, or adversarial domain adaptation methods). (3) Combine with strong augmentation simulating the target environment.

**19. Q: U-Net was published in 2015 for medical imaging. Why is it still used in self-driving 10 years later, when newer architectures exist?**
A: Several reasons. (1) **Simplicity:** The architecture is easy to understand, debug, and modify. No exotic operations. (2) **Reliability:** It works consistently across domains (medical, satellite, driving) without major architectural changes. (3) **Lightweight:** Compared to DeepLab-V3+ or Mask2Former, U-Net has fewer parameters and runs faster — important for real-time self-driving. (4) **Extensible:** Easy to swap the encoder for a pretrained backbone (ResNet50, EfficientNet) → "Smp U-Net" — getting near state-of-the-art with simple code. (5) **Skip connections were ahead of their time:** The U-Net concept of skip connections from encoder to decoder is now in DeepLab, FPN, and every modern segmentation network. U-Net was first.

---

## Common Misconceptions

**20. Q: "If a U-Net's IoU is 0.95, that's basically perfect segmentation." Is this true?**
A: Not necessarily. IoU = 0.95 means the model captures 95% of the true region with minimal false positives — but for self-driving, the remaining 5% can be catastrophic if it includes pedestrians or obstacles. A more nuanced view: report per-class IoU (background IoU might be 0.99 dominating the mean, while pedestrian IoU is only 0.45). Report boundary IoU (most segmentation errors happen at object boundaries). Compute IoU at different distances (the model might be perfect on near-by objects and poor on distant pedestrians). Real production segmentation reports a full breakdown — not a single mean IoU number. A high mIoU is necessary but not sufficient for safe deployment.
