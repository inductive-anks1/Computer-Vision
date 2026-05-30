# Lecture 11 — Resources: GANs, Conv2DTranspose, and Generative Modeling

---

## The Papers

1. **Goodfellow et al. (2014) — Generative Adversarial Networks**
   - URL: https://arxiv.org/abs/1406.2661
   - The original paper. Read in this order:
     - **Section 1 (Introduction):** the counterfeiter analogy
     - **Section 3 (Adversarial Nets):** the minimax formulation `min_G max_D V(D,G)`
     - **Section 4 (Theoretical Results):** the proof that the game converges when G = data distribution
   - **What to take away:** The minimax objective. The fact that D converges to 0.5 at the optimum (meaning it cannot distinguish real from fake).

2. **Radford, Metz, Chintala (2015) — Unsupervised Representation Learning with DCGAN**
   - URL: https://arxiv.org/abs/1511.06434
   - The first paper to make GANs work reliably on images. Introduces the "DCGAN guidelines": Conv2DTranspose for upsampling, BatchNorm, LeakyReLU, no FC layers in deep nets, tanh output.
   - **What to take away:** Section 3 (DCGAN Architecture Guidelines) — the class notebook follows these exactly.

3. **Isola et al. (2016) — Image-to-Image Translation with Conditional GANs (pix2pix)**
   - URL: https://arxiv.org/abs/1611.07004
   - The paper behind day→night, summer→winter, sketch→photo translation. Highly relevant for self-driving: rain→clear, day→night augmentations.
   - **What to take away:** Figure 1 (the dramatic visual results). Understand that GANs are not just for unconditional generation — they can do conditional transformations.

4. **Zhu et al. (2017) — Unpaired Image-to-Image Translation (CycleGAN)**
   - URL: https://arxiv.org/abs/1703.10593
   - You don't need paired (clear, rainy) image data — CycleGAN learns translations from unpaired sets. This is what makes synthetic weather augmentation practical at scale.
   - **What to take away:** The "cycle consistency" loss — the key innovation that lets it work without paired data.

5. **Arjovsky, Chintala, Bottou (2017) — Wasserstein GAN (WGAN)**
   - URL: https://arxiv.org/abs/1701.07875
   - Solves training instability with a better loss function. If you're going to use GANs in production, you'll use WGAN-GP, not vanilla GAN.

---

## High-Quality Blogs and Tutorials

1. **"GAN — A Comprehensive Review" — Jonathan Hui**
   - Multi-part series covering vanilla GAN, DCGAN, WGAN, CycleGAN, pix2pix, StyleGAN. The best single resource on the GAN family.

2. **"From GAN to WGAN" — Lilian Weng (Lil'Log)**
   - URL: https://lilianweng.github.io/posts/2017-08-20-gan/
   - Math-heavy but rigorous. Walks through the minimax derivation, divergence interpretations, and Wasserstein extension.

3. **TensorFlow DCGAN Tutorial**
   - URL: https://www.tensorflow.org/tutorials/generative/dcgan
   - The exact tutorial the class notebook is based on. Read end-to-end to fill in any gaps from class.

---

## GitHub Repos

1. **eriklindernoren/Keras-GAN**
   - Reference implementations of 20+ GAN variants in Keras: DCGAN, WGAN, CycleGAN, pix2pix, etc.
   - Study: `dcgan.py` first (matches class notebook), then `cyclegan.py` (relevant for self-driving augmentation).

2. **NVIDIA/pix2pixHD**
   - The autonomous-driving-grade version of pix2pix. Generates 2048×1024 city scenes from semantic layouts. The actual code NVIDIA uses for synthetic dataset generation.

---

## YouTube

1. **"How GANs and Diffusion Models Work" — 3Blue1Brown**
   - Beautiful visualization of the GAN training dynamics. Watch first if you're struggling with the intuition.

2. **"GAN Lectures" — DeepLearning.AI (free preview)**
   - Andrew Ng's course modules on GANs. Clean explanations of the math.

---

## Tools

**TensorBoard with GAN-specific visualizations**
- Log generator output images to TensorBoard every N steps. You'll see the progression from noise → recognizable images in real time.
- Use `tf.summary.image()` inside the training loop.

**Inception Score (IS) and Frechet Inception Distance (FID)**
- The standard metrics for evaluating GAN quality.
- FID compares the distribution of generated images to real images using Inception-V3 features (from Lecture 10).
- Lower FID = better. Real ImageNet has FID ≈ 2. State-of-the-art GANs (StyleGAN3) achieve FID ≈ 2-3 on faces.
