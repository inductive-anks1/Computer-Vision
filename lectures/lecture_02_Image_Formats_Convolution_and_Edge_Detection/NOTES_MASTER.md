# Lecture 2: Image Formats, Convolution & Edge Detection
### Master Notes

---

## 1. Types and Formats of Images

**Intuition first:**
When you save a photo on your phone, you are not storing a perfect copy of the light that hit the sensor. You are storing a compressed, encoded representation of it. Different formats make different trade-offs — some preserve every pixel perfectly, others throw away information you probably won't notice. Understanding this matters because the format you load into your CV pipeline affects both quality and file size.

### Common Image Formats

**JPEG / JPG (Joint Photographic Experts Group)**
- **Lossy compression** — some pixel information is permanently discarded during saving
- Every time you save a JPEG, quality degrades slightly (generation loss)
- Best for: photos, web images — where file size matters more than perfect accuracy
- **CV implication:** When precision matters (medical imaging, satellite imagery), never use JPEG — tiny compression artifacts can mislead a model

**PNG (Portable Network Graphics)**
- **Lossless compression** — every pixel is preserved exactly
- Supports transparency (alpha channel) — shape: `(H, W, 4)` for RGBA
- Larger file size than JPEG
- Best for: screenshots, diagrams, images that must be pixel-perfect

**GIF (Graphics Interchange Format)**
- Lossless but limited to **256 colours** per frame
- Supports animation (multiple frames)
- Used mainly for short animated images on the web
- Poor for photography; fine for simple graphics

**HEIC / HEIF (High Efficiency Image Container/Format)**
- Apple's default format on iPhones (iOS 11+)
- Better compression than JPEG with similar or better quality
- Not natively supported by all platforms — often needs conversion to JPEG/PNG for CV pipelines
- Safe format when sharing between Apple devices; convert to JPEG for broad compatibility

**Other formats worth knowing:**
- **Vector Images** (SVG, PDF) — not pixel-based; defined by mathematical curves → infinitely scalable without quality loss; rarely used in CV directly
- **RAW images** (CR2, NEF, ARW) — unprocessed sensor data from cameras; maximum quality, huge files; used in professional photography and scientific imaging
- **3D Images** — depth maps, point clouds (e.g., from LiDAR) — critical for autonomous driving

**Resize = Quality Risk:**
When you crop or expand a JPEG image, quality may be lost. This is because the JPEG compression grid gets disrupted. Always work in PNG or store uncompressed when doing repeated operations.

---

## 2. Video — Images in Time

**Intuition:**
A video is not a fundamentally different thing from images. It is simply a sequence of images (frames) played back fast enough that your brain perceives motion. The only difference between a video and a photo slideshow is the speed.

**Frames Per Second (FPS):**
- 1 second of video = N individual image frames
- Standard frame rates: **24 fps** (cinema), **30 fps** (TV/web), **60 fps** (gaming/action), **120 fps** (slow-motion)
- A 10-minute 30fps video = 10 × 60 × 30 = **18,000 individual frames**

**Video formats:** `.mp4`, `.mkv`, `.flv`, `.avi` — these are containers that hold compressed video frames + audio

**Self-driving car connection:**
A dashcam at 30fps produces 30 images per second that your pipeline must process. Real-time object detection means processing each frame in under 33ms. This is why inference speed (ms per frame) is as important as accuracy in autonomous driving.

**Reading video with OpenCV:**
```python
cap = cv2.VideoCapture('video.mp4')
while cap.isOpened():
    ret, frame = cap.read()       # frame is a (H, W, 3) BGR array
    if not ret:
        break
    # process frame here
cap.release()
```

---

## 3. What is Convolution? — The Core Operation of CNNs

**Intuition first — the flashlight analogy:**
Imagine scanning a document in a dark room with a small flashlight. The flashlight illuminates only a small patch at a time. You slide it across the document, left to right, top to bottom, examining each small patch. That sliding window process is exactly what convolution does — it scans a small filter (kernel) over the entire image, one patch at a time.

**What is a kernel/filter?**
A kernel is a small matrix of numbers (e.g., 3×3, 5×5) that defines what pattern to look for. It is the "recipe" for a specific visual feature — an edge, a blur, a sharpening effect. The kernel values are what the CNN learns during training.

**The operation — element-wise multiply and sum:**
At each position, the kernel is placed over a patch of the image. Each kernel value is multiplied by the corresponding image pixel value. All products are summed to produce one output number. This is called the **dot product** of the kernel with the local image patch.

```
Image patch:      Kernel (Sobel Vertical):   Products:
0   0   0         -1  0  +1                  0   0   0
255 255 255    ×  -2  0  +2      =           -510 0  510
255 255 255        -1  0  +1                  -255 0  255

Sum = 0 + 0 + 0 + (-510) + 0 + 510 + (-255) + 0 + 255 = 0
```

The kernel then slides one step (or more) to the right, and the calculation repeats.

**Formal notation:**
For an input image `I` and kernel `K` of size `k×k`, the output at position `(i, j)` is:

```
Output(i, j) = Σ Σ I(i+m, j+n) × K(m, n)   for m,n in [0, k-1]
```

This is **element-wise multiplication followed by summation** — exactly the same as a dot product between two flattened vectors.

**Connection to MLP (from your notes):**
In an MLP: `output = w^T × x` — a dot product between weights and all inputs simultaneously.
In a CNN: `output = kernel ⊙ patch, then sum` — a dot product, but only with a LOCAL patch.

The CNN's insight: most meaningful visual patterns are local. An edge between two regions is defined by nearby pixels, not by pixels across the entire image. So instead of connecting every pixel to every neuron (MLP), connect only local patches (CNN).

---

## 4. Output Size Formula

**Intuition:**
If you slide a 3×3 kernel across a 6×6 image without padding, you cannot start with the kernel centred on the very first pixel (the kernel would hang off the edge). You must start one step in from the border. This reduces the output size.

**Formula (no padding, stride = 1):**
```
Output size = n - k + 1
```
Where:
- `n` = input image size (assume square)
- `k` = kernel size

**Examples:**
| Input | Kernel | Output |
|-------|--------|--------|
| 6×6 | 3×3 | 6 - 3 + 1 = 4×4 |
| 8×8 | 4×4 | 8 - 4 + 1 = 5×5 |
| 339×509 (from class) | 3×3 | 337×507 |

**Why this matters:** Every convolution layer shrinks the spatial dimensions. Deep networks lose spatial resolution quickly without padding. This is why padding was introduced — to preserve size.

---

## 5. The Origin of Edge Detection — Why Kernels Were Invented

**Historical context:**
Edge detection predates neural networks by decades. In the 1960s–1970s, computer vision researchers were trying to make machines understand images using handcrafted rules. They noticed that human-recognisable objects are defined primarily by their edges and boundaries — not by flat uniform regions.

**The key insight:** An edge is a place where pixel values change rapidly. A flat wall has similar pixel values in all directions. Where the wall meets the door, values jump sharply. Detecting this jump = detecting an edge.

**How to detect rapid change mathematically:** Take the derivative. In continuous mathematics, a sudden change is a large first derivative. For discrete images (pixel grids), the derivative becomes the **difference between neighbouring pixels**.

**The Sobel filter (1968, Irwin Sobel):**
Sobel designed kernels that compute an approximation of the image gradient (rate of change) in horizontal and vertical directions:

**Sobel Vertical (detects vertical edges — horizontal gradients):**
```
[[-1,  0, +1],
 [-2,  0, +2],
 [-1,  0, +1]]
```
Intuition: Left column is −1/−2/−1, right column is +1/+2/+1, middle is zero. When applied to an image region where the LEFT side is dark (0) and the RIGHT side is bright (255), the result is large and positive. When the left side is bright and right is dark, the result is large and negative. When there's no horizontal transition, the result is near zero.

**Sobel Horizontal (detects horizontal edges — vertical gradients):**
```
[[+1, +2, +1],
 [ 0,  0,  0],
 [-1, -2, -1]]
```
Intuition: Top row is +1/+2/+1, bottom row is −1/−2/−1. Large output when there's a top-to-bottom transition in brightness.

**Why the centre column gets weight 2 (−2 and +2)?**
Sobel wanted to give more weight to the central pixel than the corners (which are diagonally positioned and slightly further away). This provides a small amount of spatial smoothing, making the edge detection more stable in the presence of noise.

---

## 6. Different Kernels and What They Do

| Kernel | Values | Effect |
|--------|--------|--------|
| **Identity** | `[[0,0,0],[0,1,0],[0,0,0]]` | Output = input unchanged — does nothing |
| **Box Blur** | all values = 1/9 | Averages each pixel with its 8 neighbours — blurs / smooths the image |
| **Gaussian Blur** | bell-shaped weights | Smarter blur — gives more weight to close neighbours; better at noise removal |
| **Sobel Vertical** | `[[-1,0,1],[-2,0,2],[-1,0,1]]` | Detects vertical edges (horizontal intensity transitions) |
| **Sobel Horizontal** | `[[1,2,1],[0,0,0],[-1,-2,-1]]` | Detects horizontal edges (vertical intensity transitions) |
| **Laplacian** | `[[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]` | Detects ALL edges (any direction) — captures rapid changes in all directions |
| **Sharpen** | `[[0,-1,0],[-1,5,-1],[0,-1,0]]` | Emphasises edges to make the image appear crisper |
| **Emboss** | `[[-2,-1,0],[-1,1,1],[0,1,2]]` | Creates a 3D embossed / relief effect |

**Key intuition for ALL these kernels:** They are all doing the same mathematical operation (convolution). The only difference is which numbers are in the kernel matrix. The kernel values are what determine the effect. In a CNN, these values are not handcrafted — they are **learned from data** during training.

---

## 7. Normalization of Convolution Output

**The problem:**
Pixel values in the input image are in [0, 255]. But after applying an edge-detection kernel (e.g., Sobel), the output values can be negative (e.g., −1020 from your class example) or much larger than 255. You cannot display or feed these into the next layer without normalisation.

**From the class example:**
Input patch (bottom rows = 255, top rows = 0) × Sobel Vertical → output = −1020

**Range after convolution:** depends on kernel values; Sobel can produce values from approximately −1020 to +1020 for an 8-bit input.

**Normalisation approach (min-max rescaling):**
```python
output_normalised = (output - output.min()) / (output.max() - output.min()) * 255
```
This rescales the range [min, max] → [0, 255].

**When to use absolute values:**
For visualising edge magnitude (ignoring direction):
```python
output_abs = np.abs(output).astype(np.uint8)
# Then clip to 0-255 if needed
```

---

## 8. OpenCV's `filter2D` — The Fast Way

After implementing convolution by hand (nested loops) in the lecture, you used OpenCV's optimised version:

```python
import cv2
import numpy as np

image = cv2.imread('image.jpg', cv2.IMREAD_GRAYSCALE)

sobel_vertical = np.array([[-1, 0, 1],
                            [-2, 0, 2],
                            [-1, 0, 1]])

output = cv2.filter2D(image, -1, sobel_vertical)
# -1 means output has same depth as input
```

The hand-rolled version is important for understanding. `cv2.filter2D` is what you use in production — it's optimised in C++ and much faster than Python loops.

**Why `range(1, rows-1)` in the manual implementation?**
Because a 3×3 kernel centred at row 0 would need row −1, which doesn't exist. So you skip the border pixels (row 0, row-1, col 0, col-1). This is why the output is smaller by `k-1` in each dimension.

---

## 9. Self-Driving Car Connection — Module 1

This lecture builds `modules/feature_extractor.py`.

- **Edge detection is the first real feature extraction step** in the pipeline
- Lane lines on a road are horizontal and vertical edges
- Object boundaries (car silhouettes, pedestrians) are detected by edge maps
- In the full pipeline, `feature_extractor.py` will take a raw image from `data_loader.py` and output edge maps that downstream modules can use

```python
# What feature_extractor.py will eventually look like:
def extract_edges(image: np.ndarray, method: str = 'sobel') -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if method == 'sobel':
        gx = cv2.filter2D(gray, -1, SOBEL_VERTICAL)
        gy = cv2.filter2D(gray, -1, SOBEL_HORIZONTAL)
        return np.sqrt(gx**2 + gy**2)  # gradient magnitude
```

---

## Summary Table

| Concept | Key Point |
|---------|-----------|
| JPEG | Lossy — smaller files, quality lost permanently |
| PNG | Lossless — every pixel preserved, larger files |
| HEIC/HEIF | iPhone format — better than JPEG, convert for CV pipelines |
| Video | Sequence of frames; 30fps = 30 images/second |
| Convolution | Slide kernel over image; element-wise multiply + sum at each position |
| Kernel/Filter | Small matrix of numbers defining what feature to detect |
| Output size formula | `n - k + 1` (no padding, stride=1) |
| Sobel Vertical | Detects vertical edges; columns: [−1, 0, +1] |
| Sobel Horizontal | Detects horizontal edges; rows: [+1, 0, −1] |
| Identity kernel | `[[0,0,0],[0,1,0],[0,0,0]]` — output = input |
| Blur kernel | All 1/9 — averages neighbourhood, smooths image |
| Laplacian | `[[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]` — detects all edges |
| Normalisation | Map convolution output from [min, max] → [0, 255] |
| `cv2.filter2D` | OpenCV's optimised convolution — use in production |
| MLP vs CNN | MLP: dot product with ALL pixels; CNN: dot product with LOCAL patch only |
