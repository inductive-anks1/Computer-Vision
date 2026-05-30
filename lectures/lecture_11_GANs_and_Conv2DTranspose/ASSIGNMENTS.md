# Lecture 11 — Assignments: GANs, Conv2DTranspose, and Synthetic Data

> Gate rule: all 4 assignments submitted before Lecture 12 opens.
> Each assignment uses a DIFFERENT self-driving car use case where generative models add value.
> Mixing concepts from prior lectures throughout.

---

## Assignment 1 — Reproduce: MNIST DCGAN from Scratch + Conv2DTranspose Math

**Type:** Reproduce from scratch  
**Prior concepts:** Lectures 3 (output size formula), 8 (transfer-learning training loop), 9 (use_bias=False with BN)  
**Self-driving use case:** Training a tiny GAN proves the technique before scaling to driving images

### Task

Reproduce the class notebook's MNIST DCGAN. Verify every Conv2DTranspose output shape with the formula.

**Part A: Implement the generator and discriminator from scratch**

Use the exact architectures from the class notebook (Dense → Reshape → 3× Conv2DTranspose for G; 2× Conv2D + Flatten + Dense for D).

**Part B: Verify Conv2DTranspose math manually**

For each Conv2DTranspose layer in the generator, compute the expected output shape using:
```
H_out = (H_in − 1) × stride − 2 × padding + kernel_size + output_padding
```

Fill in the table:
```
Layer                                                 | Input H | stride | padding | kernel | H_out | Verify
Conv2DTranspose(128, 5, stride=1, same)               | 7       | 1      | 2       | 5      | ???   | ???
Conv2DTranspose(64,  5, stride=2, same)               | 7       | 2      | 2       | 5      | ???   | ???
Conv2DTranspose(1,   5, stride=2, same)               | 14      | 2      | 2       | 5      | ???   | ???
```

Note: `padding='same'` translates roughly to `padding = (kernel − 1) / 2` for the formula.

**Part C: Train for ≥20 epochs and visualize progression**

Save 16 generated images every 5 epochs. Stitch into a 4×5 grid (5 epochs across, 4 samples per epoch). Save as `outputs/gan_progression.png`.

**Required output:**
1. Generator and Discriminator `model.summary()`
2. Conv2DTranspose math verification table (all rows verified ✓)
3. Final generator val loss and discriminator val loss
4. The progression grid showing noise → digits

**Metric to report in DONE.md:** Final losses; whether generated digits are recognizable.

---

## Assignment 2 — Experiment: Conv2DTranspose vs UpSampling2D — Which Upsampling Wins?

**Type:** Modify and measure  
**Prior concepts:** Lecture 3 (convolution math), Lecture 10 (1×1 conv), Lecture 11 (learnable upsampling)  
**Self-driving use case:** Synthetic dashcam patch generation — quality matters for downstream training

### Task

Build TWO generator variants for the same MNIST GAN task:
1. **Generator A:** Uses Conv2DTranspose (learnable upsampling, as in class)
2. **Generator B:** Uses UpSampling2D + Conv2D (fixed upsampling + learnable conv after)

The discriminator stays identical. Train both for 15 epochs. Compare:
- Final discriminator confidence on G's output (lower → better G)
- Parameter count
- Per-epoch wall-clock time
- Visual quality of generated digits

**Architecture differences:**

```python
# Generator A (Conv2DTranspose)
x = layers.Conv2DTranspose(64, 5, strides=2, padding='same', use_bias=False)(x)

# Generator B (UpSampling + Conv2D)
x = layers.UpSampling2D(size=2)(x)
x = layers.Conv2D(64, 5, padding='same', use_bias=False)(x)
```

**Required output table:**
```
Variant                     | Params  | Time/epoch | Final D(G(z)) | Visual quality
----------------------------|---------|------------|---------------|----------------
A: Conv2DTranspose          | XX,XXX  | Xs         | 0.XX          | Sharp / Blurry / Checkerboard
B: UpSampling + Conv2D      | XX,XXX  | Xs         | 0.XX          | Sharp / Blurry
```

**Answer in comments:**
1. Which variant produces sharper images?
2. Conv2DTranspose is known to produce "checkerboard artifacts" — did you observe this?
3. For real-time inference (Lecture 7's autonomy budget), which would you choose?

**Metric to report in DONE.md:** The full comparison table; one sentence on which variant you'd use for synthetic driving data generation.

---

## Assignment 3 — Pipeline: Build `modules/synthetic_data_gen.py`

**Type:** Integrate into the self-driving pipeline  
**Prior concepts:** Lectures 5+8+9 (backbone interfaces), Lecture 6 (augmentation), Lecture 11 (GAN training)  
**Self-driving use case:** Synthetic dashcam patch generator for rare-event augmentation

### Task

Build `modules/synthetic_data_gen.py` — a GAN-based synthetic data generator for the self-driving pipeline. It generates fake **64×64×3 RGB dashcam-style patches** that can be added to training datasets to increase diversity (especially for rare-event classes).

```python
# modules/synthetic_data_gen.py

class SyntheticDashcamGenerator:
    """
    DCGAN-style generator for synthetic 64×64×3 dashcam patches.
    
    Use cases in the pipeline:
      - Augment training data for rare-event classes (e.g., night scenes)
      - Generate synthetic "negative" examples for binary classifiers
      - Provide synthetic patches for adversarial robustness testing
    """
    NOISE_DIM = 100
    OUTPUT_SHAPE = (64, 64, 3)
    
    def __init__(self):
        self.generator = None
        self.discriminator = None
        self.gen_optimizer = None
        self.disc_optimizer = None
        self.cross_entropy = None
    
    def build_generator(self):
        """
        Generator architecture for 64×64×3 output:
          Dense(8 × 8 × 256) → Reshape(8, 8, 256)
          Conv2DTranspose(128, 5, stride=2)  → (16, 16, 128)
          Conv2DTranspose(64,  5, stride=2)  → (32, 32, 64)
          Conv2DTranspose(3,   5, stride=2, activation='tanh')  → (64, 64, 3)
        """
        ...
    
    def build_discriminator(self):
        """
        Discriminator: 3× strided Conv2D + Flatten + Dense(1).
        Input: (64, 64, 3) → output: 1 logit.
        """
        ...
    
    def compile(self, lr=1e-4):
        """Set up loss function and two separate Adam optimizers."""
        ...
    
    def train_step(self, real_batch, batch_size):
        """Single training step — two GradientTapes + alternate updates."""
        ...
    
    def train(self, dataset, epochs=20):
        """Full training loop. Returns history dict with gen_loss, disc_loss per epoch."""
        ...
    
    def generate(self, n_samples=16, seed=None):
        """
        Generate N synthetic dashcam patches.
        Returns: np.ndarray of shape (n_samples, 64, 64, 3), values in [0, 1]
        (already rescaled from tanh's [-1, 1] for direct display)
        """
        ...
    
    def augment_dataset(self, real_X, real_y, n_synthetic_per_class):
        """
        Generate synthetic samples for each class and append to real dataset.
        Returns: (X_combined, y_combined) suitable for training a downstream classifier.
        For multi-class synthesis, you'd need a conditional GAN — for this assignment,
        generate UNCONDITIONAL synthetic patches and assign a "synthetic" placeholder label.
        """
        ...
    
    def save(self, path): ...
    def load(self, path): ...
```

**Test runner requirements:**

1. Create a synthetic 4-class dashcam dataset (small — 100 images per class at 64×64×3)
2. Train the GAN on the entire dataset (mixed classes, unconditional) for 20 epochs
3. Generate 16 synthetic patches with `generate()` and visualize as 4×4 grid → save `outputs/v11_synthetic_patches.png`
4. Use `augment_dataset()` to create an augmented training set
5. Train backbone_v1 on (a) real only, (b) real + synthetic — compare val_accuracy:
   ```
   Training Data           | Size  | Val Accuracy
   ------------------------|-------|-------------
   Real only               | 320   | 0.XX
   Real + synthetic        | 640   | 0.XX
   ```
6. Save generator checkpoint: `checkpoints/synthetic_dashcam_gen.h5`

**Metric to report in DONE.md:** Synthetic patch visualization, val_accuracy comparison table.

---

## Assignment 4 — Research: Read the GAN Paper + Mode Collapse + Conditional Generation Design

**Type:** Research and design  
**Prior concepts:** Lectures 5-10 (every prior architecture and TL pattern), Lecture 11 (GAN training)  
**Self-driving use case:** Designing a conditional GAN for class-specific synthetic augmentation

### Part A: Read the original GAN paper

Read: https://arxiv.org/abs/1406.2661

Mandatory sections:
- Section 1 (Introduction): the counterfeiter analogy
- Section 3 (Adversarial Nets): the minimax formulation and Algorithm 1
- Section 4.1 (Global Optimality): why D converges to 0.5

### Part B: Mode collapse demonstration

Deliberately induce mode collapse in your MNIST GAN from Assignment 1:
- Reduce noise_dim to 4 (instead of 100) — restricts the generator's expressiveness
- Use a powerful discriminator (deeper than the class notebook) with no Dropout
- Train for 30 epochs

You should observe: the generator outputs very few distinct digit types (maybe only "1" and "7").

**Required output:**
1. Visualize 16 samples from your collapsed generator — save as `outputs/mode_collapse_demo.png`
2. Count how many DISTINCT digit types appear (manually inspect the grid)
3. Compare with your healthy GAN from Assignment 1 (should show all 10 digits)

### Part C: Design a Conditional GAN for self-driving

Sketch (in pseudocode / a written design doc) a **Conditional GAN** (cGAN) for self-driving that generates dashcam patches conditioned on a weather class.

Input to generator: `(noise_vector, weather_label)`  
Output of generator: `(64, 64, 3)` patch that LOOKS LIKE the given weather class

Discriminator receives: `(image, weather_label)` → outputs single logit (real-and-matching-label vs everything else)

Answer:
1. How do you combine the noise vector and the weather label inside the generator?  
   (Hint: one-hot encode the label, concatenate with noise OR use a learned embedding lookup)
2. Why does the discriminator also need the label?  
   (Hint: it must verify not just "real" but "matches the claimed class")
3. What would the loss function look like? Is it still binary?

### Part D: Written Analysis

1. From the paper: at the global optimum, D(x) = 0.5 for ALL x. Explain why this is the right "winning condition" for the GAN game.

2. The class notebook uses the "non-saturating" generator loss `cross_entropy(1, fake_output)` instead of the theoretical `-cross_entropy(0, fake_output)`. Why?  
   (Hint: gradient saturation when D is confident)

3. In the self-driving pipeline, name TWO situations where GAN-generated synthetic data is BETTER than collecting more real data, and ONE situation where it is WORSE.

**Metric to report in DONE.md:** Mode collapse visualization + distinct digit count; the cGAN design doc; answer to question 3.
