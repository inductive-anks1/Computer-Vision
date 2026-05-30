# Lecture 1: Introduction to Computer Vision & Visual Cortex
### Master Notes

---

## 1. What is Computer Vision — and Why is it Hard?

**Intuition first:**
When you look at a coffee mug, you instantly know it's a mug — even if it's upside down, partially hidden, in bad lighting, or drawn as a cartoon. You've never struggled with this. Machines do. That gap — between raw pixels and meaningful understanding — is exactly what Computer Vision tries to close.

**Formal definition:** Computer Vision is the field of giving machines the capability to understand and interpret images and videos the way humans do.

**The Semantic Gap:**
A machine sees a 225×225 image as a grid of numbers like `[10, 10, 16]` per pixel. It has no concept of "face", "road", or "stop sign." The challenge is bridging the gap between pixels (raw numbers) and semantics (meaning). This is the central problem CV has been trying to solve for 70 years.

**Where CV fits in the AI landscape:**
```
Data Science / AI
├── Tabular Data  →  Classical ML, MLP
├── Text          →  NLP
└── Images/Video  →  Computer Vision   ← this course
```

**Key applications from the lecture:**
- Facial recognition (security, phone unlock)
- Object detection (what objects are in this image?)
- Medical diagnosis (detecting tumours from scans)
- Retinal health monitoring
- Security cameras keeping track of systems
- Autonomous driving (detecting roads, pedestrians, signs)
- Agriculture (crop disease detection via drone footage)

---

## 2. The Human Visual Cortex — How Our Brain Sees

**Intuition first:**
Your brain does not process an image all at once like a flatbed scanner. It processes it in stages — first detecting simple edges, then shapes, then full objects. Think of it like reading: you do not read a whole paragraph in one glance; you decode letters → words → sentences → meaning. Vision is the same strategy, just applied to pixels.

**The hierarchy (from lecture diagram):**

```
Raw light from the world
         ↓
  Retina / LGN          →  Pre-filters raw input (like lens + noise reduction)
         ↓
     V1 (Primary)        →  Detects EDGES and ORIENTATIONS
         ↓
    V2 / V4              →  Detects SHAPES, TEXTURES, COLOURS
         ↓
  IT (InferoTemporal)    →  Recognises full OBJECTS (faces, cars, animals)
         ↓
   Naming output         →  "That is a fish" / "That is a person"
```

**Three key takeaways (from your notes):**
1. Multiple layers in the visual cortex — not a single magic step
2. Each layer is responsible for a different level of feature (edges → shapes → objects)
3. Hierarchical relation between layers — each layer feeds the next

**Self-driving car connection:** A dashcam frame goes through the exact same kind of pipeline in a CNN. Early layers detect lane edges, later layers detect cars and pedestrians, the final layer classifies the whole scene.

---

## 3. The Hubel & Wiesel Cat Experiment (1959–1962)

**Why this matters more than anything else in this lecture:**
This experiment is the single piece of neuroscience that directly inspired modern deep learning. Understanding it deeply is what separates someone who just uses CNNs from someone who truly understands why they work.

**The experiment:**
David Hubel and Torsten Wiesel inserted tiny electrodes into the visual cortex of an anaesthetised cat. They then projected different visual stimuli onto a screen — dots, bars, moving edges — while recording which neurons fired.

**What they discovered — the two cell types:**

**Simple Cells (in V1):**
Neurons that respond to an oriented edge at a SPECIFIC position and angle on the retina.
- Show a horizontal bar in the top-left → one neuron fires
- Tilt the bar 45° → a different neuron fires
- Move the bar to the right → the first neuron stops firing, a new one takes over
- These cells are sensitive to BOTH the orientation AND the exact location of the edge

**Complex Cells (in V1):**
Neurons that respond to an oriented edge regardless of its EXACT position.
- Show a horizontal bar anywhere in the cell's receptive field → it fires
- These cells have SPATIAL INVARIANCE — they detect "a horizontal edge exists here somewhere" without caring exactly where

**The analogy:**
Think of a bouncer at a club. A *simple cell bouncer* will only let you in if you show your ID in the top-right corner, standing exactly 2 feet from the door. A *complex cell bouncer* lets you in as long as you show your ID somewhere within arm's reach — position doesn't matter. Complex cells are the smarter, more robust version.

**Why it won the Nobel Prize in 1981:**
It was the first scientific proof that the brain processes visual information in a hierarchical, feature-detecting way — not as a single holistic snapshot. The brain literally builds up its understanding of a scene from simple to complex, layer by layer.

**The direct mapping to CNNs:**

| Visual Cortex | CNN Equivalent |
|--------------|----------------|
| Simple cells detecting oriented edges in V1 | First conv layer filters learning edge detectors |
| Complex cells with spatial invariance | Max pooling (ignores exact position, keeps strongest signal) |
| V2/V4 detecting shapes and textures | Middle layers combining edges into shapes |
| IT cortex recognising full objects | Final fully-connected layers classifying objects |

The CNN is not just loosely "inspired" by the brain — it is a direct computational model of the visual cortex hierarchy.

---

## 4. Why CNNs Beat MLPs for Images

**Intuition first:**
Imagine you want to recognise a stop sign. An MLP flattens the entire 224×224 image into 150,528 numbers and tries to find the pattern across ALL of them simultaneously, with no sense of which pixels are neighbours. A CNN scans the image with a small 3×3 window, first finding edges, then shapes, then the red octagon — exactly like your visual cortex strategy.

**The MLP problem — three reasons it fails:**

1. **Too many parameters:** A 224×224 RGB image = 150,528 values. First MLP layer with 1,000 neurons = 150M parameters. Just for one layer. Impossible to train efficiently.

2. **No spatial awareness:** To an MLP, the pixel at position (10, 10) and the pixel at (10, 11) are completely unrelated inputs — they just happen to be adjacent in a long vector. There is no concept of "these two pixels are neighbours."

3. **No translation invariance:** If a cat moves 5 pixels to the right, the MLP sees a completely different input vector and may fail to recognise it. CNNs handle this naturally with weight sharing and pooling.

**Why CNN wins:**
- Uses small local filters (e.g., 3×3) that slide across the image — captures local spatial patterns
- Shares weights — the same edge detector filter works anywhere in the image (huge parameter saving)
- Builds hierarchy: edges → textures → shapes → objects
- Dramatically fewer parameters, much better generalisation

---

## 5. Historical Timeline

**1950s–1960s:** Hubel & Wiesel discover hierarchical feature processing in the visual cortex. The theoretical foundation for deep learning is laid, though nobody knows it yet.

**1998:** Yann LeCun publishes LeNet-5. First practical CNN, trained on MNIST digits. Works well but compute and data are limited — it cannot scale to complex images.

**2012 — The Real Breakthrough:** AlexNet wins the ImageNet Large Scale Visual Recognition Challenge (ILSVRC). Top-5 error dropped from ~26% to ~15.3%. Three ingredients aligned simultaneously:
- **GPU** — made training deep networks feasible in days instead of months
- **Big Data** — ImageNet: 1.2 million labelled images across 1,000 categories
- **Deep architecture** — 8 layers, ReLU activations, dropout regularisation

**2020–2024:** Vision Transformers (ViT) challenge CNN dominance for large-scale tasks. Foundation models, multimodal AI (images + text). Rapid iteration continues.

**The lesson:** CV breakthroughs happen when the right architecture meets the right hardware and the right data. All three must align.

---

## 6. What is an Image? Pixels Explained

**Intuition:** An image is a mosaic. Zoom into any digital photo far enough and you see a grid of tiny coloured squares. Each square is one pixel. The finer the grid (more pixels), the more detail you can see — the higher the resolution.

**Formal definition:** A digital image is a 2D grid of pixels where each pixel stores a numeric intensity value representing the amount of light at that location.

**Pixel value range: 0 to 255**
- 0 = pure black (no light)
- 255 = pure white (maximum light)
- 127 = medium grey

**Why 0–255?** Standard images use 8 bits per channel. 8 bits can store 2^8 = 256 different values (0 through 255). This is enough precision that the human eye cannot perceive the steps between adjacent values — gradients appear perfectly smooth.

**Image quality depends on pixel count:**
- A 6×6 image has 36 pixels — too coarse for most tasks
- A 100×100 image has 10,000 pixels
- A 1920×1080 HD image has ~2 million pixels
- More pixels = more detail = better quality

---

## 7. Grayscale vs RGB

**Intuition for Grayscale:**
Strip away all colour and keep only brightness. Every pixel becomes a single number: how dark or light is this point? Like converting a colour photo to black-and-white.

**Intuition for RGB:**
Any colour of light can be made by mixing Red, Green, and Blue in different proportions. Your monitor does this physically — each pixel has three sub-pixels (R, G, B) lit to different intensities. By mixing them, any colour is produced.

**Grayscale:**
- Shape: `(H, W)` — 2D array
- Each pixel: one value, 0–255 representing brightness
- Example 6×6 image: 36 total values

**RGB:**
- Shape: `(H, W, 3)` — 3D array
- Each pixel: three values [R, G, B], each 0–255
- Example 6×6 image: 6×6×3 = 108 total values
- Example pixel: `[255, 0, 0]` = pure red, `[0, 255, 0]` = pure green, `[255, 255, 255]` = white

**Critical OpenCV gotcha:**
OpenCV reads images in **BGR** order (Blue, Green, Red) — NOT RGB. This is a legacy convention. When you read an image and display it with matplotlib (which expects RGB), colours will look wrong unless you convert:
```python
rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
```
Forgetting this is the single most common beginner bug in OpenCV.

**The grayscale conversion formula:**
```
gray = 0.299 × R + 0.587 × G + 0.114 × B
```
Why not a simple average (1/3 each)? Because the human eye is most sensitive to green (~59%), moderately to red (~30%), and least sensitive to blue (~11%). Using equal weights would produce images that look perceptually wrong to humans. This formula matches human perception.

---

## 8. Images as NumPy Arrays — The Code Reality

**Mental model:** Every image operation you will ever write is just arithmetic on NumPy arrays. A blur is a weighted average. An edge detector is a specific matrix multiplication. Brightness adjustment is adding a constant. Once you fully internalise "image = array", everything downstream makes sense.

```python
import cv2
import numpy as np

# Load image — returns numpy array, dtype=uint8, shape=(H, W, 3), values 0-255
image = cv2.imread('image.jpg')

print(image.shape)     # (225, 225, 3) — height, width, channels
print(image.dtype)     # uint8

# Access single pixel at row 10, column 20 → returns [B, G, R] array
pixel = image[10, 20]  # e.g., [10, 10, 16]

# Access individual channel of that pixel (index 2 = R in BGR)
red_value = image[10, 20, 2]

# Extract entire Red channel as a 2D array
red_channel = image[:, :, 2]   # shape: (225, 225)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
print(gray.shape)      # (225, 225) — 2D now, no channel dimension

# Convert to float for maths (prevents overflow/underflow)
image_float = image.astype(np.float32) / 255.0   # values now in [0.0, 1.0]
```

**Why always convert to float before arithmetic:**
`uint8` wraps around at 255. So `255 + 10 = 9` in uint8 arithmetic — completely wrong. Always cast to `float32` before doing any pixel-level maths.

---

## 9. Self-Driving Car Connection — Module 0

Everything in this lecture directly builds `modules/data_loader.py` — the foundation of the entire pipeline.

A dashcam produces a stream of frames. Each frame is a `(H, W, 3)` BGR NumPy array from `cv2.imread()`. The data loader module must:
1. Read images reliably from disk
2. Convert BGR → RGB for internal consistency
3. Normalise pixel values to [0, 1] for neural network inputs
4. Report shape, dtype, and per-channel statistics

The quality of every downstream module — detector, segmentor, classifier — depends on how cleanly the data loader handles these basics.

---

## Summary Table

| Concept | Key Point |
|---------|-----------|
| Computer Vision | Machines understanding images/videos — bridging pixels to meaning |
| Semantic Gap | Pixels are numbers; meaning is what we need to extract |
| Visual Cortex | Hierarchical: edges (V1) → shapes (V2/V4) → objects (IT) |
| Hubel & Wiesel | Proved hierarchical feature detection in the brain → inspired CNNs |
| Simple cells | Detect edges at specific position and orientation |
| Complex cells | Detect edges regardless of exact position (spatial invariance) |
| CNN vs MLP | CNN mimics visual cortex hierarchy; MLP has no spatial awareness |
| 2012 breakthrough | AlexNet: GPU + Data + Deep CNN = ImageNet dominance |
| Pixel | Single grid point; value 0 (black) to 255 (white) |
| Grayscale | One channel (brightness): shape (H, W) |
| RGB | Three channels R, G, B: shape (H, W, 3) |
| OpenCV BGR | OpenCV reads BGR not RGB — always convert for display |
| Grayscale formula | 0.299R + 0.587G + 0.114B — weighted for human perception |
| Image as array | numpy array: uint8 for storage, float32 for computation |
