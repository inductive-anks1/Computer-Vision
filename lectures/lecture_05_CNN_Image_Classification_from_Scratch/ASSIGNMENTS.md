# Lecture 5 — Assignments: CNN Image Classification from Scratch

> Gate rule: all 4 assignments submitted before Lecture 6 opens.
> Every assignment must produce a measurable numeric output — no vague text in DONE.md.
> Domain: self-driving car scene classification throughout.

---

## Assignment 1 — Reproduce: 4-Block CNN for Driving Scene Classification

**Type:** Reproduce from scratch  
**Prior concepts:** Lectures 2–4 (convolution, padding/stride, pooling, RGB conv, parameter counting)

### Task

Build a 4-block CNN classifier for driving scene classification using Keras Sequential API. Use synthetic images (no internet download required).

**Architecture to reproduce exactly:**
```
Input: (64, 64, 3)
Conv2D(32, 3×3) + ReLU → MaxPooling2D(2×2)
Conv2D(64, 3×3) + ReLU → MaxPooling2D(2×2)
Conv2D(128, 3×3) + ReLU → MaxPooling2D(2×2)
Conv2D(128, 3×3) + ReLU → MaxPooling2D(2×2)
Flatten → Dense(256) + ReLU → Dense(2) + Softmax
```

**Classes:** 2 — `day_clear` vs `night_rainy`

**Synthetic data generation:** Create 200 synthetic images per class using NumPy:
- `day_clear`: bright images (mean pixel ~180) with random variation
- `night_rainy`: dark images (mean pixel ~40) with random vertical streaks

**Required output:**
1. `model.summary()` — print it, verify total parameters manually using the formula `N × (k×k×C_in + 1)`
2. Train for 10 epochs, print final `train_accuracy` and `val_accuracy`
3. Run inference on 1 test image of each class, print predicted probabilities

**Metric to report in DONE.md:** `val_accuracy = X.XX` after 10 epochs

---

## Assignment 2 — Modify & Experiment: Architecture Comparison Study

**Type:** Modify and measure  
**Prior concepts:** Lecture 4 (parameter counting), Lecture 3 (pooling), Lecture 5 (training, history curves)

### Task

Compare 3 architectures on the same driving scene dataset from Assignment 1. For each architecture, report: parameter count, training time (seconds), final val_accuracy.

**Architecture A — Shallow (2 blocks):**
```
Conv2D(32, 3×3) + MaxPool → Conv2D(64, 3×3) + MaxPool → Flatten → Dense(2, softmax)
```

**Architecture B — Standard (4 blocks, same as A1):**
```
Same as Assignment 1
```

**Architecture C — GAP instead of Flatten:**
```
Same 4 conv blocks, but replace Flatten + Dense(256) with GlobalAveragePooling2D → Dense(2, softmax)
```

**Required output:** A printed table like:
```
Architecture | Params  | Train Time | Val Acc
-------------|---------|------------|--------
Shallow      | XX,XXX  | X.Xs       | 0.XX
Standard     | XXX,XXX | X.Xs       | 0.XX
GAP          | XX,XXX  | X.Xs       | 0.XX
```

**Then answer (in a comment at the bottom of your script):**
- Which architecture has the fewest parameters?
- Which has the highest val_accuracy?
- Why does the GAP version have far fewer parameters than Standard?

**Metric to report in DONE.md:** The full table, plus which architecture you'd use for a real-time dashcam system and why.

---

## Assignment 3 — Pipeline: Build `backbone_v1.py`

**Type:** Integrate into the self-driving pipeline  
**Prior concepts:** Lectures 2–4 (feature_extractor.py, data loading), Lecture 5 (full training pipeline)

### Task

Create `modules/backbone_v1.py` — the first trained CNN backbone for the self-driving car pipeline.

**What to implement:**

```python
# modules/backbone_v1.py

class DrivingSceneClassifier:
    CLASSES = ['day_highway', 'day_city', 'night', 'parking']
    INPUT_SHAPE = (64, 64, 3)
    
    def build_model(self) -> tf.keras.Model:
        """4-block CNN, Softmax output for 4 classes."""
        ...
    
    def train(self, X_train, y_train, epochs=15, validation_split=0.2):
        """Train and return history dict with keys: accuracy, val_accuracy, loss, val_loss."""
        ...
    
    def predict(self, bgr_image: np.ndarray) -> dict:
        """
        Single image inference.
        Input: BGR image (any size)
        Output: {'class': 'day_highway', 'confidence': 0.87, 'all_probs': [...]}
        """
        # resize to 64×64, BGR→RGB, normalize /255, expand_dims, predict
        ...
    
    def save(self, path: str):
        ...
    
    def load(self, path: str):
        ...
```

**Synthetic dataset:** Create 100 images per class (4 classes) using NumPy:
- `day_highway`: bright (mean ~160), horizontal grey stripes (road lanes)
- `day_city`: bright (mean ~140), random coloured blobs (cars, buildings)
- `night`: dark (mean ~30), small bright spots (headlights)
- `parking`: medium brightness, grid-like lines

**Required output:**
1. Train for 20 epochs, plot training curves and save as `outputs/backbone_v1_curves.png`
2. Call `predict()` on one synthetic image of each class, print results
3. Final `val_accuracy` must be ≥ 60% (synthetic data is noisy, this is achievable)

**Metric to report in DONE.md:** `val_accuracy = X.XX` and the predict() output for all 4 classes

---

## Assignment 4 — Research: Filter and Feature Map Visualization

**Type:** Research and design  
**Prior concepts:** Lecture 5 (filter visualization, intermediate models), Lecture 4 (what conv kernels detect)

### Task

After training `backbone_v1.py` from Assignment 3, visualize what it learned.

**Part A: Filter Visualization**

```python
def visualize_filters(model, layer_index=0, n_filters=8):
    """
    Extract and plot the filters from the specified conv layer.
    Normalize to [0,1] before plotting.
    For an RGB input layer: plot each filter's 3 channels separately.
    Returns: None (saves figure to outputs/filters_layer{layer_index}.png)
    """
    ...
```

Run this for layer 0 (first Conv2D) and layer 2 (second Conv2D).

**Part B: Feature Map Visualization**

```python
def visualize_feature_maps(model, image, layer_index=0, n_maps=8):
    """
    Build an intermediate model outputting at layer_index.
    Run image through, plot the first n_maps feature maps.
    Returns: None (saves figure to outputs/feature_maps_layer{layer_index}.png)
    """
    ...
```

Run this on a synthetic `night` scene image at layer 0, 2, and 4.

**Part C: Analysis (written in code comments)**

After running Parts A and B, answer:
1. What patterns do the first-layer filters seem to detect? (edges? colours? textures?)
2. How do the feature maps change from layer 0 to layer 4? (more abstract? smaller? sparser?)
3. If you were designing a self-driving car, which feature maps would you want the backbone to produce? Why?

**Required output:** 4 saved PNG files in `outputs/`, each named correctly. Print the shapes of filters and feature maps.

**Metric to report in DONE.md:** List the 4 PNG filenames + one observation per layer about what you see.
