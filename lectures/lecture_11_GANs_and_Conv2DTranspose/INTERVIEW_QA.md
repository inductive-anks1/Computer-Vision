# Lecture 11 — Interview Questions: GANs and Conv2DTranspose

---

## Foundational (asked at all levels)

**1. Q: What is a GAN and what makes it different from a CNN classifier?**
A: A Generative Adversarial Network consists of two neural networks competing in a minimax game: a Generator (G) that takes random noise as input and outputs a fake image, and a Discriminator (D) that takes images and classifies them as real or fake. Unlike a CNN classifier (which is a discriminative model learning `P(label|image)`), a GAN is a generative model that learns the data distribution `P(image)` — it produces NEW images that look like the training data. The two networks train together: G improves at faking, D improves at catching, eventually reaching equilibrium where D cannot tell real from fake.

**2. Q: What is the latent space in a GAN? Why is the input random noise?**
A: The latent space is the input space of the generator — typically a low-dimensional vector (e.g., 100 dimensions) of random numbers sampled from a standard normal distribution. The generator learns a mapping from this compressed latent space to the high-dimensional image manifold. Random noise serves as the "seed" for image generation — different noise vectors produce different images. The latent space is continuous, so interpolating between two noise vectors produces smooth morphing between two generated images.

**3. Q: Write the loss functions for the generator and discriminator in a GAN.**
A:
- **Discriminator loss** = `BCE(1, D(real)) + BCE(0, D(fake))` — penalizes D for misclassifying either real (should be 1) or fake (should be 0).
- **Generator loss** = `BCE(1, D(G(z)))` — penalizes G when D correctly identifies G's output as fake. G's only goal is to make D output 1 (real) for its fakes.

**4. Q: Why does the generator use Conv2DTranspose instead of regular Conv2D?**
A: Conv2DTranspose performs LEARNABLE UPSAMPLING — it grows the spatial dimensions of its input. A regular Conv2D either preserves or shrinks spatial size (via stride > 1). The generator must transform a 100-dim noise vector into a 28×28 (or larger) image — it needs to UPSAMPLE. Conv2DTranspose with stride=2 doubles the spatial dimensions while having learnable weights, unlike UpSampling2D which uses a fixed (nearest-neighbor or bilinear) interpolation.

**5. Q: Why is `tanh` used as the activation in the final generator layer?**
A: `tanh` outputs values in `[-1, 1]`. The real training images are normalized to `[-1, 1]` (using `(image - 127.5) / 127.5`) before being fed to the discriminator. The generator output must match this range — if it were `[0, 1]` (from sigmoid) or `[0, ∞)` (from ReLU), the discriminator could trivially distinguish fake from real by checking the value range alone. Matching ranges forces the discriminator to learn meaningful visual features.

**6. Q: Why does the GAN training loop use TWO GradientTapes and TWO optimizers?**
A: The generator and discriminator have separate trainable parameters. They need independent gradient computations: `gen_tape` records operations to compute gradients w.r.t. generator weights, `disc_tape` records w.r.t. discriminator weights. Two separate Adam optimizers maintain INDEPENDENT momentum buffers — if you used one optimizer, the momentum of G's gradients would mix with D's, destabilizing training. This is why the class notebook writes `generator_optimizer = Adam(1e-4); discriminator_optimizer = Adam(1e-4)`.

**7. Q: At the optimal point of GAN training, what value should the discriminator output?**
A: 0.5 for ALL inputs — both real and fake. At equilibrium, the generator has perfectly learned the data distribution, so fake images are indistinguishable from real ones. The discriminator's best strategy is to GUESS — output 0.5 (50% probability) for everything. This is the theoretical winning condition for the generator, derived in Section 4 of the original Goodfellow paper.

---

## Intermediate (2-3 YOE level)

**8. Q: Why use `BatchNormalization` in the generator but `Dropout` in the discriminator?**
A: BatchNorm stabilizes GAN training by normalizing layer activations — generators are highly unstable and BN is essential. Dropout in the discriminator serves a different purpose: it deliberately weakens the discriminator. If D becomes too strong, G's gradient signal vanishes (D outputs 0.99 for real, 0.01 for fake → flat sigmoid → tiny gradients). Dropout randomly zeros out D's neurons, preventing it from overpowering G. The two networks must improve together.

**9. Q: Compute the Conv2DTranspose output size for input H=7, stride=2, padding=2 (same), kernel=5.**
A: Formula: `H_out = (H_in − 1) × stride − 2 × padding + kernel_size + output_padding`. With output_padding=0: `H_out = (7 − 1) × 2 − 2×2 + 5 + 0 = 12 − 4 + 5 = 13`. With `padding='same'` and stride=2, Keras adjusts to produce exactly `H_in × 2 = 14`. The class notebook's generator goes 7 → 7 → 14 → 28 by carefully choosing strides.

**10. Q: What is mode collapse and how do you detect it?**
A: Mode collapse occurs when the generator finds ONE (or a few) outputs that consistently fool the discriminator and produces only that mode. For a MNIST GAN, you might generate only "1"s instead of all 10 digit classes. Detection: visualize many generated samples — if they all look similar despite different input noise, mode collapse has occurred. Quantitatively, you can compute Inception Score (IS) on generated samples — low IS often indicates low diversity.

**11. Q: Why does the class notebook use `BinaryCrossentropy(from_logits=True)` instead of adding a sigmoid to the discriminator output?**
A: Numerical stability. Sigmoid + cross-entropy computed separately can produce numerical issues when logits are very large (saturating sigmoid). `from_logits=True` tells the loss function to apply sigmoid internally using a numerically stable algorithm (log-sum-exp trick). The result is the same as `sigmoid + BCE(reduce_mean(...))` but more stable, especially in fp16 training.

**12. Q: What is the `@tf.function` decorator on the train_step function?**
A: It tells TensorFlow to TRACE the function and compile it into a static computation graph — instead of running each TF op individually in eager mode (which has Python overhead per op). The compiled graph runs much faster, especially over thousands of iterations. The trade-off: harder to debug — `print()` statements, Python breakpoints, and dynamic Python control flow may not work the same way inside `@tf.function`-decorated code.

**13. Q: Why is the generator loss `cross_entropy(ones, fake_output)` instead of `−cross_entropy(zeros, fake_output)`?**
A: The two are mathematically related but differ in gradient behavior. The theoretical minimax loss for G is `minimize log(1 − D(G(z)))`, which translates to `cross_entropy(zeros, fake_output)` with a negative sign. EARLY in training, D easily identifies fakes — `D(G(z)) ≈ 0` — making `log(1 − D(G(z))) ≈ log(1) = 0`. The gradient vanishes; G can't learn. The "non-saturating" loss `cross_entropy(ones, fake_output)` provides strong gradients when D is confident, allowing G to learn from the start. This is Goodfellow's recommendation in Section 3 of the paper.

**14. Q: How does Conv2DTranspose differ from UpSampling2D followed by Conv2D?**
A: Conceptually they're similar (upsample + learnable conv), and in many cases they can be substituted. Differences: (1) Conv2DTranspose fuses upsampling and convolution into ONE operation — slightly faster, fewer parameters than the separate version. (2) Conv2DTranspose can produce "checkerboard artifacts" when stride and kernel size are mismatched (e.g., stride=2 with kernel=3) — uneven contribution from kernel positions creates visible grid patterns. UpSampling2D + Conv2D is cleaner artifact-wise but is two layers. Modern GANs (StyleGAN) prefer UpSampling + Conv2D to avoid artifacts.

---

## Advanced / Tricky

**15. Q: Your GAN's discriminator loss drops to 0.001 within 5 epochs while the generator loss skyrockets. What's happening and how do you fix it?**
A: Discriminator dominance — D has become too strong, classifying real with confidence ~1 and fake with confidence ~0. G's gradients vanish (saturated sigmoid in D's output) and G can't improve. Fixes: (1) Reduce D's learning rate (e.g., D_lr = G_lr / 4); (2) Train G multiple steps per D step; (3) Increase Dropout in D; (4) Add noise to D's inputs (instance noise); (5) Use Wasserstein loss (WGAN) which avoids the saturation issue entirely.

**16. Q: Why does a 100-dim noise vector work for generating 28×28 = 784 pixel images? Isn't this lossy?**
A: It IS a compressed representation — but real images live on a low-dimensional manifold within the 784-dim pixel space. Most random 28×28 pixel arrays are noise; only a small subset look like digits. The "digit manifold" has much fewer effective dimensions than 784. The generator learns a mapping from a 100-dim latent space to this digit manifold. 100 dimensions is plenty of capacity to represent variations within MNIST (different digits, styles, slants). For more complex datasets (CelebA faces, ImageNet), higher noise_dim (e.g., 512) is used.

**17. Q: In the original paper, Algorithm 1 specifies "for k steps train D, for 1 step train G". The class notebook trains them 1:1. Is this correct?**
A: Yes — the 1:1 ratio is the most common practical choice. The k:1 ratio in the paper was theoretical guidance to ensure D stays "near-optimal" for G to receive good gradients. In practice, 1:1 with carefully tuned learning rates works just as well and is simpler. Modern variants like WGAN-GP recommend 5:1 (D trained 5 times per G step) but vanilla GANs typically use 1:1.

**18. Q: What is the difference between a Conditional GAN (cGAN) and a vanilla GAN?**
A: Vanilla GAN: G takes noise → outputs an unconditional image (e.g., any MNIST digit). You cannot ask for a specific digit. Conditional GAN: G takes (noise, label) → outputs a class-conditional image. Architecture: concatenate one-hot encoded label with noise vector (or use learned embedding). The discriminator also receives the label — it must verify the image matches the claimed class. Use case: generate synthetic "night highway" images on demand, not random scenes. pix2pix and CycleGAN are advanced conditional GANs.

**19. Q: GANs are notorious for being hard to evaluate. What metrics are used?**
A: Two standard metrics: (1) **Inception Score (IS):** Pass generated images through Inception-V3 (from Lecture 10) and compute `KL(p(y|x) || p(y))`. High IS = images are classifiable (sharp) AND diverse. (2) **Frechet Inception Distance (FID):** Compute Inception-V3 features for both real and generated sets, fit Gaussians to each, compare via Frechet distance. Lower FID = generated distribution is closer to real. FID is preferred today — it's more correlated with human judgment. For self-driving, you'd compute FID between your generated dashcam patches and real dashcam patches.

---

## Common Misconceptions

**20. Q: "Once trained, the discriminator is the useful network — the generator is just a side effect." Is this true?**
A: No — usually the opposite. The DISCRIMINATOR is the side effect; the GENERATOR is what you keep. After training, you discard the discriminator and use the generator to produce synthetic data, do image translation, or interpolate in the latent space. The class notebook explicitly saves only the generator (`generator.save('generator_model_final.keras')`). The discriminator's only purpose is to provide a training signal for the generator — once G is good enough, D has done its job. (Exception: in some downstream applications like semi-supervised learning, the discriminator's learned features ARE used — but this is unusual.)
