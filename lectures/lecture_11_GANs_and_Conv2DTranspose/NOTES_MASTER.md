# Lecture 11 — GANs, Conv2DTranspose, and Generative Modeling: Master Notes

> This lecture introduces a fundamentally different kind of neural network. Until now, every model you built was a **discriminative model** — it takes an image and outputs a label. GANs are **generative models** — they take random noise and output a NEW image that looks like real data. The implications for self-driving cars are huge: synthetic rain, synthetic night scenes, synthetic rare events (a deer running across a highway) — all without collecting them in the real world.

---

## 1. The Big Idea: Two Networks in a Game

### From classification to generation

Every model you've built (LeNet, AlexNet, VGG, ResNet, Inception) maps **image → label**. Given a picture of a cat, output "cat". This is **discriminative modeling** — you learn `P(label | image)`.

GANs do something completely different. They learn `P(image | training_data_distribution)`. Given the MNIST dataset, a GAN learns to **generate** new 28×28 grayscale digit images that look like they came from MNIST but were never actually in the dataset.

### The adversarial setup (Goodfellow et al. 2014)

The genius idea: instead of writing a complex objective function for "make a realistic image", set up two networks that **compete**:

- **Generator (G):** Takes random noise → outputs a fake image. Goal: fool the discriminator.
- **Discriminator (D):** Takes an image → outputs probability that it's real (not generated). Goal: catch the generator.

They train against each other. The generator gets better at faking; the discriminator gets better at catching. Like a counterfeiter (G) vs. a bank teller (D) — both improve through competition.

### Why this works

The discriminator gives the generator a **learnable, dynamic objective**. Hand-coding "make a realistic image" is impossible — what is realistic? Pixel-MSE loss produces blurry images. Perceptual loss requires a pretrained model. The discriminator IS the loss function, and it adapts as the generator improves.

**Slide quote:** "Generator tries to generate fake data, by random noise (latent space)."  
"Discriminator: trying to discriminate between fake & real."

---

## 2. The Generator: From Noise to Image

### Input: Random noise (latent vector)

```python
noise_dim = 100
noise = tf.random.normal([batch_size, noise_dim])  # shape (batch_size, 100)
```

Each element of the noise vector is sampled from a standard normal distribution. This 100-dimensional vector is called the **latent vector** — it lives in the **latent space**. Different noise vectors produce different generated images.

### The latent space intuition

Think of the latent space as a "menu of all possible images" — but it's only 100-dimensional, while the image space (28×28 = 784 pixels) is 784-dimensional. The generator learns a mapping from this compressed 100-dim space to the 784-dim image manifold.

**Why noise from normal distribution?** Continuous, smooth — small changes in `z` produce small changes in the output image. You can interpolate between two noise vectors and see smooth morphing between two generated images.

### Architecture (from the class notebook)

```
Input:  z (100-dim noise vector)
   │
Dense(7×7×256, use_bias=False)        → (7×7×256 = 12,544)
BatchNormalization
LeakyReLU
Reshape(7, 7, 256)                     → (7, 7, 256)
   │
Conv2DTranspose(128, 5×5, stride=1, same, no bias)  → (7, 7, 128)
BatchNormalization, LeakyReLU
   │
Conv2DTranspose(64, 5×5, stride=2, same, no bias)   → (14, 14, 64)   ← UPSAMPLES 2×
BatchNormalization, LeakyReLU
   │
Conv2DTranspose(1, 5×5, stride=2, same, no bias, tanh)  → (28, 28, 1)   ← UPSAMPLES 2×
   │
Output: 28×28×1 image in [-1, 1] range
```

### Key design choices

**`tanh` final activation:** Outputs are in `[-1, 1]`. This matches the normalization of the real training images: `(image - 127.5) / 127.5`. If your generator outputs `[0, 1]` but you trained the discriminator on `[-1, 1]` real images, the discriminator will distinguish them by range alone — trivial.

**`use_bias=False`:** BatchNorm has its own learnable shift parameter β. Adding a conv bias creates redundant parameters that get subtracted out during BN normalization. Same logic as in ResNet (Lecture 9).

**LeakyReLU instead of ReLU:** ReLU's flat zero region for negative inputs blocks gradient flow during training. The generator needs strong gradient signals from the discriminator — LeakyReLU's small negative slope (default 0.3) ensures gradients always flow.

**BatchNormalization:** Stabilizes training. GANs are notoriously unstable; BN normalizes layer activations and prevents the generator from collapsing.

---

## 3. Conv2DTranspose — Learnable Upsampling

### The problem: how do you go from small to big?

A regular Conv2D layer DOWNSAMPLES (with stride>1) or preserves spatial size. To generate a 28×28 image from a 100-dim vector, we need to UPSAMPLE. We start at 7×7 and need to grow to 14×14 then 28×28.

### Two upsampling options

**Option A: Plain upsampling (no learnable parameters)**
```python
layers.UpSampling2D(size=(2, 2))   # nearest-neighbor copy of each pixel
```
Output is bigger but blurry. The model has no control over HOW the upsampling happens — it's hardcoded.

**Option B: Conv2DTranspose (learnable upsampling)**
```python
layers.Conv2DTranspose(N, (k, k), strides=(2, 2), padding='same')
```
Output is bigger AND learnable. The model learns the optimal upsampling kernel during training.

### The math (from the slides)

```
H_out = (H_in − 1) × stride − 2 × padding + kernel_size + output_padding
W_out = (W_in − 1) × stride − 2 × padding + kernel_size + output_padding
```

**Example (from the slides):** Input 3×3, stride=2, padding=0, kernel=2, output_padding=0
```
H_out = (3 − 1) × 2 − 2(0) + 2 + 0 = 4 + 2 = 6
```
A 3×3 input becomes 6×6 — doubled spatial size.

**Example with stride=1 (from the slides):** Input 3×3, stride=1, padding=0, kernel=2
```
H_out = (3 − 1) × 1 − 2(0) + 2 + 0 = 2 + 2 = 4
```
A 3×3 input becomes 4×4 — slightly larger.

### How Conv2DTranspose actually computes (the slide diagram)

For each input pixel, the transpose conv:
1. Multiplies the input value by every position of the kernel
2. Spreads those products across an output region (size = kernel size)
3. Adds up overlapping contributions from adjacent input pixels

**The slide example:**
```
Input  3×3:                                    Kernel 2×2:
[2, 3, 1]                                      [1, 2]
[0, 4, 2]   * each pixel writes a 2×2 stamp →  [3, 4]
[1, 6, 7]      to the output, summed
```
Each output pixel is the sum of contributions from up to 4 nearby input pixels (depending on overlap). The output is 4×4.

### Two interpretations of Conv2DTranspose

From the slides:
1. **"Backward convolution"** — mathematically equivalent to reversing the forward pass of a normal Conv2D
2. **"Upsampling with learnable parameters"** — view it as `UpSampling2D + Conv2D` but in one fused operation

### Use cases beyond GANs

- **Generative models:** GANs, VAEs (this lecture)
- **Image segmentation:** U-Net, DeepLab (decoder upsamples from low-resolution feature maps to per-pixel labels — covered in Lecture 18)
- **Super-resolution:** Up-scaling small images to large ones (SRGAN, ESRGAN)

---

## 4. The Discriminator: Real vs Fake Classifier

### Architecture (from the class notebook)

```
Input:  (28, 28, 1) image
   │
Conv2D(64, 5×5, stride=2, same)        → (14, 14, 64)
LeakyReLU, Dropout(0.3)
   │
Conv2D(128, 5×5, stride=2, same)       → (7, 7, 128)
LeakyReLU, Dropout(0.3)
   │
Flatten                                  → (7 × 7 × 128 = 6,272)
Dense(1)                                 → 1 logit (real vs fake)
   │
Output: a single number (logit) — high = real, low = fake
```

### Key design choices

**No sigmoid at the output:** The Dense(1) layer outputs a raw logit. `BinaryCrossentropy(from_logits=True)` applies the sigmoid internally — more numerically stable than computing sigmoid then crossentropy separately.

**Strided Conv2D (no MaxPool):** Strided convs are learnable downsampling. MaxPool would discard information arbitrarily; strided conv lets the model learn what to keep.

**LeakyReLU + Dropout:** Same logic as the generator — keep gradients flowing. Dropout adds noise that prevents the discriminator from getting too strong too fast (which would starve the generator of gradient signal).

### Why the discriminator must NOT become too strong

If the discriminator is perfect (always 1.0 for real, 0.0 for fake), the generator's gradient is essentially zero — there's no gradient signal saying "make this more realistic." Both networks must improve TOGETHER. Dropout, lower LR for D, and careful balancing are the practical tools to prevent D from overpowering G.

**Slide quote:** "Once training is done, then discriminator will classify as 0.5"

This means: at the optimal point, the discriminator is GUESSING. It cannot tell real from fake. The generator has won the game — it produces images indistinguishable from real ones.

---

## 5. Loss Functions — The Two-Player Game

### Discriminator loss (from the class notebook)

```python
def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)   # real → label 1
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)  # fake → label 0
    total_loss = real_loss + fake_loss
    return total_loss
```

**What this is doing:**
- For real images, the discriminator should output high (target = 1). `cross_entropy(1, real_output)` penalizes when `real_output` is low.
- For fake images, the discriminator should output low (target = 0). `cross_entropy(0, fake_output)` penalizes when `fake_output` is high.
- Total = sum of both. D is trained to MINIMIZE this.

### Generator loss (from the class notebook)

```python
def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)  # G wants D to think fake is real
```

**What this is doing:**
- The generator's only goal: make the discriminator output 1 for its fake images.
- It treats its OWN output as if it should be classified as real (target = 1).
- If D outputs low (correctly identifies fake), G's loss is high → strong gradient to improve.
- If D outputs high (fooled), G's loss is low → less to improve, plateau.

### The minimax formulation (from the paper)

Goodfellow's paper writes the GAN objective as:
```
min_G max_D  E_x~p_data [log D(x)] + E_z~p_noise [log(1 − D(G(z)))]
```

Translation:
- D wants to **maximize** this (be good at telling real from fake)
- G wants to **minimize** this (fool D into thinking fakes are real)

In practice, the "non-saturating" generator loss `cross_entropy(1, fake_output)` is used instead of the theoretical `-cross_entropy(0, fake_output)` because it provides stronger gradients early in training.

---

## 6. The Training Loop — Alternating Updates

### The 7-step recipe (from the slides)

1. Generate some fake data (random noise → generator → fake images)
2. Generate dummy images (synonym for fake)
3. Take a batch of real and dummy images
4. Pass them to the discriminator and TRAIN it (compute losses, update D weights)
5. Calculate the losses
6. Train the generator (compute G loss based on D's output, update G weights)
7. Save the generator model
   → **Do this for multiple epochs**

### The Keras implementation (from the class notebook)

```python
@tf.function
def train_step(images):
    noise = tf.random.normal([BATCH_SIZE, noise_dim])
    
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_images = generator(noise, training=True)
        real_output = discriminator(images, training=True)
        fake_output = discriminator(generated_images, training=True)
        
        gen_loss  = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)
    
    # Compute gradients separately for G and D
    gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
    gradients_of_discriminator = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
    
    # Apply updates
    generator_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))
```

### Why TWO GradientTapes?

You need to compute gradients separately for G and D:
- D's gradients flow through both real and fake outputs
- G's gradients flow ONLY through fake outputs (back through the discriminator into the generator)

`gen_tape` records operations for G's gradient computation. `disc_tape` records operations for D's. They're computed independently and applied to their respective networks with separate optimizers.

### Why two SEPARATE optimizers?

```python
generator_optimizer = tf.keras.optimizers.Adam(1e-4)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)
```

Adam keeps running averages of gradients per parameter. If you used the same optimizer for both networks, its momentum buffers would mix gradients from G and D — destabilizing training.

### `@tf.function` decorator

Compiles the train_step function into a TensorFlow graph (instead of running in eager mode). Faster execution, especially over thousands of iterations. The trade-off: harder to debug (no Python breakpoints work inside the compiled function).

---

## 7. Why GANs Are Hard to Train

GANs are notoriously unstable. The 5 most common failure modes:

### Mode collapse
The generator finds ONE image that fools the discriminator and produces only that image. Output diversity collapses. You see the same MNIST digit (e.g., always "3") regardless of noise.

**Fix:** Use minibatch discrimination, or label smoothing, or add noise to the discriminator inputs.

### Discriminator dominance
D becomes too good too fast. Its output is always 0.99 for real, 0.01 for fake. Gradient for G is essentially zero. G stops learning.

**Fix:** Lower D's learning rate; add Dropout in D; train G for multiple steps per D step.

### Vanishing gradients (generator)
Early in training, fake images are obviously fake. D classifies them with high confidence. The generator's loss `cross_entropy(1, fake_output)` has tiny gradients because the sigmoid is saturated.

**Fix:** Use the non-saturating loss (which we did in the class notebook) instead of the theoretical `min log(1-D(G(z)))`.

### Oscillation
G and D keep "swapping wins" — never converge to a stable equilibrium. Loss curves oscillate forever without improving.

**Fix:** Lower learning rates, gradient penalty (WGAN-GP), spectral normalization.

### Sensitivity to hyperparameters
A 2× change in learning rate, batch size, or noise dimension can take a working GAN to total failure. Reproducibility is hard.

**Fix:** Follow paper-recommended values (Adam(1e-4), batch_size=64-256, noise_dim=100).

---

## 8. The MNIST GAN — Complete Walkthrough

The class notebook trains a GAN on MNIST. Here's the full picture:

### Dataset preparation
```python
(train_images, _), (_, _) = tf.keras.datasets.mnist.load_data()
train_images = train_images.reshape(60000, 28, 28, 1).astype('float32')
train_images = (train_images - 127.5) / 127.5   # normalize to [-1, 1] to match tanh output
```

### Hyperparameters
```python
BUFFER_SIZE = 60000
BATCH_SIZE = 256
EPOCHS = 100
noise_dim = 100
```

### Visualization at each epoch
A fixed seed (`tf.random.normal([16, 100])`) is used to generate 16 sample images at the end of every epoch. Saved as PNG. The progression from random noise → recognizable digits is the canonical GAN demo.

### Output ranges
- Real images: normalized to `[-1, 1]`
- Generator output: `tanh` activation → `[-1, 1]` (matches real)
- For display: `predictions = (predictions + 1) / 2.0` to bring back to `[0, 1]`

---

## 9. GANs in the Self-Driving Pipeline

### Use case 1: Synthetic data generation for rare events
Real-world dataset of "deer crossing highway" might contain 10 examples. A GAN trained on driving footage can generate thousands of synthetic variations. Train the object detector on real + synthetic data.

### Use case 2: Adverse weather simulation
**CycleGAN** (Lecture 19) can translate "clear day" → "heavy rain" while preserving the scene. Use to augment a daytime-only training set with synthetic rain images.

### Use case 3: Night-time scene generation
**pix2pix** translates day → night. Useful for training models without expensive night-time data collection.

### Use case 4: Sensor failure simulation
Generate synthetic "camera lens dirt" or "windshield fogging" patches to overlay on real images. Train the perception model to be robust.

### Use case 5: Privacy-preserving data sharing
Train a GAN on driving footage that contains license plates and faces. The GAN learns the DISTRIBUTION but doesn't memorize specific instances. Share the GAN, not the original data — PII-free.

### Use case 6: Adversarial robustness testing
Use GANs to generate adversarial examples — synthetic images that look normal to humans but cause your perception model to fail. Identify weaknesses before deployment.

### Pipeline progression
- `backbone_v1.py` through `backbone_v4.py` — discriminative classifiers (Lectures 5–10)
- **`modules/synthetic_data_gen.py`** (this lecture) — generative model producing synthetic driving patches
- These two combine: train your backbone on real + synthetic data to improve robustness on rare conditions

---

## 10. Conv2DTranspose Beyond GANs

The Conv2DTranspose layer is broadly useful. Three places where it appears in modern self-driving pipelines:

### Image segmentation decoders (Lecture 18)
DeepLab, U-Net, SegFormer all need to upsample from `(H/32, W/32, C)` features back to per-pixel `(H, W, 1)` segmentation masks. Conv2DTranspose does this.

### Feature Pyramid Networks (FPN)
Object detection at multiple scales requires combining deep semantic features (small spatial size) with shallow detail features (large spatial size). The deep features are upsampled via Conv2DTranspose before fusion.

### Depth estimation
A depth estimator outputs a per-pixel depth map at the same resolution as the input. Encoder-decoder architectures use Conv2DTranspose in the decoder to recover spatial resolution.

The "learnable upsampling" intuition is the unifying theme — when you need to go from low-res to high-res with control, Conv2DTranspose is the answer.
