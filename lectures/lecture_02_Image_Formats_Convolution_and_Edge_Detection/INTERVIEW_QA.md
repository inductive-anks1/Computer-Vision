# Lecture 2: Image Formats, Convolution & Edge Detection
### Interview Questions (~20 High-Probability Questions)

---

## Foundational (asked at all levels)

**Q1. What is the difference between JPEG and PNG? When would you use each in a CV pipeline?**
> A: JPEG uses lossy compression — some pixel data is permanently discarded for smaller file size. PNG is lossless — every pixel is preserved exactly. In a CV pipeline: use PNG for images that require pixel-exact values (medical scans, binary masks, intermediate pipeline outputs). Use JPEG for large natural image datasets where storage matters and minor compression artefacts are acceptable. Never save intermediate processing results as JPEG — repeated saves degrade quality.

**Q2. What is a convolution kernel (filter)?**
> A: A kernel is a small matrix of numbers (e.g., 3×3) that defines what feature to extract from a local image patch. The convolution operation slides this kernel across the image, at each position computing the element-wise multiplication between the kernel and the underlying image patch, then summing all products into one output value. Different kernel values produce different effects: edge detection, blurring, sharpening, etc.

**Q3. What is the output size when applying a 3×3 kernel to a 6×6 image without padding?**
> A: Output size = n − k + 1 = 6 − 3 + 1 = 4×4. In general, for an n×n input with a k×k kernel (stride=1, no padding): output is (n−k+1) × (n−k+1). The reduction occurs because the kernel cannot be centred on border pixels without going out of bounds.

**Q4. What does the Sobel vertical kernel detect?**
> A: The Sobel vertical kernel `[[-1,0,1],[-2,0,2],[-1,0,1]]` detects vertical edges — regions where pixel intensity transitions horizontally (left to right). It computes an approximation of the horizontal gradient. High positive output = bright-to-dark transition from left to right; High negative output = dark-to-bright transition; Near zero = no horizontal change.

**Q5. What is the identity kernel and what does it do?**
> A: `[[0,0,0],[0,1,0],[0,0,0]]`. Applying this produces an output identical to the input — it leaves the image unchanged. Useful for testing convolution implementations and as a baseline.

---

## Intermediate

**Q6. What is the relationship between video and images from a programming standpoint?**
> A: A video is a sequence of image frames played at a certain frame rate (FPS). When you read a video with `cv2.VideoCapture`, each `cap.read()` call returns one frame — a standard `(H, W, 3)` BGR NumPy array. All image processing operations apply identically to video frames. The challenge is doing this fast enough to maintain real-time performance.

**Q7. Why does convolution output need normalisation, and how do you do it?**
> A: Edge-detection kernels produce outputs with values outside [0, 255]. Sobel on an 8-bit image can produce values from approximately −1020 to +1020. These cannot be stored as uint8 or displayed directly. Min-max normalisation rescales the output: `normalised = (output − min) / (max − min) × 255`. Alternatively, take the absolute value (for edge magnitude) and then clip/scale.

**Q8. Why is the centre row/column of the Sobel kernel weighted by 2 instead of 1?**
> A: Sobel designed the kernel to give more weight to the central pixel's neighbours than to the diagonal corners. Corner positions are slightly further away (diagonal distance = √2 × pixel spacing). Weighting the central row/column by 2 provides a small amount of spatial smoothing, making the operator more robust to noise while still detecting edges accurately.

**Q9. What is the difference between Sobel and Laplacian edge detection?**
> A: Sobel computes the first-order derivative (gradient) in a specific direction — either horizontal or vertical. It finds regions where brightness changes in one direction. The Laplacian computes the second-order derivative in all directions simultaneously. It responds to any edge, regardless of orientation. Laplacian is more sensitive to noise (second derivatives amplify noise more than first derivatives). In practice, Canny edge detection uses Sobel-like gradients followed by non-maximum suppression and hysteresis thresholding.

**Q10. How does convolution differ from the dot product in an MLP?**
> A: In an MLP, the dot product is computed between the weight vector and ALL input values simultaneously — every neuron is connected to every input. In a CNN, the convolution is a dot product between a small kernel and only a LOCAL patch of the image — a 3×3 kernel is a 9-element dot product. This locality is the key advantage: it exploits the spatial structure of images (nearby pixels are related) and enables weight sharing (the same kernel is applied everywhere).

**Q11. You apply a 5×5 kernel to a 100×100 image. What is the output size?**
> A: 100 − 5 + 1 = 96×96. This is why deep networks need padding — without it, stacking many conv layers rapidly shrinks the spatial dimensions to zero.

**Q12. What is the HEIC format and why does it matter for CV pipelines?**
> A: HEIC (High Efficiency Image Container) is Apple's default photo format on iPhone. It achieves better compression than JPEG at equal or higher quality. The problem for CV pipelines: it is not universally supported — OpenCV and many other libraries cannot read HEIC directly on all platforms. Images must be converted to JPEG or PNG before being processed. Always check image formats when building pipelines that ingest user-uploaded photos.

**Q13. Why do edge detectors like Sobel work on grayscale images rather than colour images?**
> A: Edges are defined by intensity transitions — where brightness changes rapidly. Grayscale captures intensity directly. For colour images, you can either convert to grayscale first, or apply the gradient computation to each channel separately and combine the results. Most classical edge detectors operate on grayscale for simplicity. In a CNN, the kernels naturally extend to multi-channel inputs (covered in Lecture 5).

---

## Advanced / Tricky

**Q14. Implement convolution from scratch in NumPy in 5 lines.**
> A:
```python
def convolve2d(img, kernel):
    k = kernel.shape[0]
    rows, cols = img.shape
    out = np.zeros((rows - k + 1, cols - k + 1))
    for i in range(rows - k + 1):
        for j in range(cols - k + 1):
            out[i, j] = np.sum(img[i:i+k, j:j+k] * kernel)
    return out
```
> This is O(H × W × k²) — vectorised implementations (via `as_strided` or FFT) are much faster.

**Q15. What is the difference between convolution and cross-correlation? Does it matter in deep learning?**
> A: True mathematical convolution flips the kernel 180° before sliding it across the image. Cross-correlation does not flip the kernel. In deep learning, what is called "convolution" in CNN literature is actually cross-correlation — the kernel is NOT flipped. This distinction does not matter in practice because: (1) the kernel values are learned, not handcrafted — a flipped kernel would just learn the flipped values anyway; (2) the mathematical properties important for CNNs (weight sharing, local connectivity) hold for both operations.

**Q16. Why does a box blur (all 1/9) produce a more "blurry" result for larger kernels?**
> A: A k×k box blur averages each pixel with all pixels in a k×k neighbourhood. Larger k = larger neighbourhood = more averaging = smoother result. With a 3×3 kernel, each pixel is the average of 9 pixels. With a 21×21 kernel, each pixel averages 441 pixels. Mathematically, the spatial frequency response of the box filter cuts off at a frequency inversely proportional to k — larger k removes higher spatial frequencies (fine details) more aggressively.

**Q17. How would you detect both horizontal AND vertical edges simultaneously using Sobel?**
> A: Apply Sobel_x (vertical kernel) and Sobel_y (horizontal kernel) separately to get gradients Gx and Gy. Then compute the gradient magnitude: `magnitude = sqrt(Gx² + Gy²)`. This gives the overall edge strength at every pixel regardless of orientation. Optionally compute gradient direction: `angle = arctan2(Gy, Gx)` — this tells you the direction each edge is pointing.

---

## Common Misconceptions

**Q18. "JPEG is fine for all CV tasks because the compression loss is invisible to the human eye." True or false?**
> A: False. JPEG introduces artefacts — particularly DCT block artefacts at sharp edges and colour banding. While these are often invisible to humans, they can mislead CV models. A classifier trained on lossless PNG images may behave differently on JPEG versions of the same image. For tasks where pixel-level precision matters (segmentation, medical imaging, satellite analysis), always use lossless formats. For large-scale classification datasets (ImageNet), JPEG is acceptable.

**Q19. "The Sobel kernel detects edges — so applying it twice will detect even sharper edges." True or false?**
> A: False. Applying Sobel twice does NOT double the edge response. The first Sobel computes the first derivative (gradient). Applying Sobel again to the output computes a gradient of a gradient — essentially a second derivative. This detects zero-crossings (places where the first derivative changes sign) which are different from edges in the original image. This is actually how the Laplacian-of-Gaussian (LoG) filter works — and it produces a different effect from Sobel.

**Q20. "A larger kernel always detects better edges." True or false?**
> A: False. Larger kernels average over a bigger neighbourhood, which introduces blurring that can mask thin edges and merge nearby edges. Larger kernels are better at detecting coarse, thick boundaries and are more robust to noise. Smaller kernels (3×3) are better at detecting fine, precise edges. The optimal kernel size depends on the scale of features in the image. This is why multi-scale approaches (applying kernels of different sizes and combining results) are often used in practice.
