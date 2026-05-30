# Lecture 6 — Interview Questions: Callbacks, Data Augmentation, and ImageNet

---

## Foundational (asked at all levels)

**1. Q: What is a Keras callback and why do you use it?**
A: A callback is an object that Keras calls at specific points during training: at the start/end of each epoch, each batch, or the entire training run. Callbacks let you monitor training and automate decisions — save the best model, stop early, reduce learning rate — without modifying the training loop. Without callbacks, you'd have to manually implement all this logic, restart training, and risk losing your best model weights.

**2. Q: What does `save_best_only=True` do in ModelCheckpoint?**
A: It only saves the model to disk when the monitored metric improves (e.g., `val_loss` decreases). Without it, the model is saved every epoch, and the final file is always the epoch-N model — which may be worse than epoch-N/2 due to overfitting. `save_best_only=True` ensures the checkpoint always contains the globally best model seen so far.

**3. Q: What is the `patience` parameter in EarlyStopping?**
A: `patience=N` means: if the monitored metric hasn't improved for N consecutive epochs, stop training. A patience of 1 stops at the first bad epoch (too aggressive — normal noise causes this). A patience of 5–10 is standard. Higher patience is used for noisy validation metrics or when the training dataset is small and batches are highly variable.

**4. Q: Why should you never augment the validation or test set?**
A: Augmentation introduces randomness — the same image produces different pixels each time. If you augment validation, you're measuring performance on a different image each epoch, making it impossible to compare across epochs or across experiments. The validation set must represent real-world distribution to give an honest accuracy estimate. Augmentation is a training-time trick to prevent overfitting, not a preprocessing step for inference.

**5. Q: Name 5 standard augmentation techniques and the real-world condition each simulates.**
A: (1) `rotation_range`: camera tilt, banked roads. (2) `horizontal_flip`: mirror-image road scenes, left/right symmetry. (3) `zoom_range`: objects at different distances. (4) `width_shift_range` / `height_shift_range`: camera position variation, car drifting in lane. (5) `brightness_range`: day/night, tunnel entrance, direct sunlight. (6) `shear_range`: perspective distortion from non-frontal camera angle.

**6. Q: What is ImageNet and why does it matter for transfer learning?**
A: ImageNet is a dataset of 14M+ images across 21,841 categories. The ILSVRC challenge used 1.2M images across 1,000 categories. It matters because CNNs trained on ImageNet develop general-purpose visual features (edges, textures, shapes, object parts) in their lower layers. These features transfer to new tasks — starting with ImageNet weights is almost always better than random initialization, especially when your target dataset is small.

**7. Q: What does `restore_best_weights=True` do in EarlyStopping?**
A: After early stopping fires, the model's weights are restored to those from the best epoch (lowest val_loss or highest val_accuracy), not the final epoch. Without this, you stop training when progress plateaus but your model still has the overfit weights from the last epoch. `restore_best_weights=True` is equivalent to also using `ModelCheckpoint` with `save_best_only=True` and then reloading — it just does it automatically in memory.

---

## Intermediate (2-3 YOE level)

**8. Q: How does ReduceLROnPlateau decide when to reduce the learning rate?**
A: It monitors a metric (usually `val_loss`) and counts consecutive epochs without improvement. When that count exceeds `patience`, it multiplies the current learning rate by `factor` (typically 0.1–0.5). The standard interaction with EarlyStopping is: ReduceLROnPlateau patience = 3 (gives the model a new learning rate to try), EarlyStopping patience = 5–10 (stops if even the new LR doesn't help). `min_lr` prevents the LR from going so small that updates are numerically zero.

**9. Q: If augmentation is applied on-the-fly, does the model ever see the exact same image twice?**
A: Technically yes — augmentation is random, so occasionally the transformation parameters happen to be identity (no rotation, no flip, etc.). But in practice, with `rotation_range=10, horizontal_flip=True, zoom_range=0.1` etc., the probability of identical augmentation for the same image in two different epochs is extremely low. Effectively, the model sees a unique view of each image every epoch, which is why augmentation acts as a dataset size multiplier.

**10. Q: What is the difference between `model.save()` and `model.save_weights()`?**
A: `model.save()` saves everything: architecture (JSON/protobuf), weights (all layer values), optimizer state (Adam's momentum + velocity), and compilation config (loss, metrics). You can restore the complete training state. `model.save_weights()` saves only the weight tensors — smaller file, faster, but you must rebuild the exact architecture before loading. Use `save()` for checkpointing during training; `save_weights()` for deployment where you want to minimize file size.

**11. Q: Why is `horizontal_flip=True` safe for road scene classification but dangerous for traffic sign classification?**
A: Road scenes (highway, city, parking) are roughly left-right symmetric — a flipped highway image still looks like a highway. But traffic signs are NOT symmetric: a flipped left-turn arrow becomes a right-turn arrow; a flipped "do not enter" sign could resemble a different sign. Training on flipped sign images would teach the model wrong associations. Always consider domain semantics before choosing augmentation types.

**12. Q: What is the ILSVRC top-5 error metric and why was it used instead of top-1?**
A: Top-5 error: the true label is NOT in the model's top-5 predictions. Top-1 error: the model's single best prediction is wrong. ILSVRC used top-5 because many ImageNet categories are visually very similar (200 varieties of dogs, 100 types of insects). Missing the exact species of dog but getting "Labrador" vs "Golden Retriever" is forgivable — getting "tree frog" instead of any dog breed is not. Top-5 measures meaningful errors.

**13. Q: What is the `{epoch:02d}` format string in ModelCheckpoint's filepath?**
A: It's Python format string syntax embedded in the filepath template. `{epoch:02d}` inserts the current epoch number formatted as a 2-digit integer (zero-padded: epoch 7 → `07`, epoch 23 → `23`). `{val_loss:.4f}` inserts the validation loss rounded to 4 decimal places. This lets you inspect saved checkpoints by name to find the best one without loading each one.

**14. Q: What happens if your training set is very small (200 images) and you use heavy augmentation?**
A: With heavy augmentation, each image becomes many different synthetic examples — effectively multiplying your dataset. However, if augmentation is too aggressive (rotation_range=90, extreme zoom), the generated images become unrealistic and don't represent the real data distribution. The model could learn to classify heavily warped images correctly but still fail on normal images. Rule of thumb: augmentation should produce images that could plausibly appear in your real deployment environment.

---

## Advanced / Tricky

**15. Q: Can you use ModelCheckpoint and EarlyStopping simultaneously monitoring different metrics?**
A: Yes, and this is a valid pattern. Example: `ModelCheckpoint(monitor='val_accuracy', mode='max')` to save the best accuracy checkpoint, while `EarlyStopping(monitor='val_loss', patience=5)` to stop based on loss. They operate independently. The checkpoint saves the accuracy-optimal model; early stopping terminates based on loss. However, the most common and safe pattern is to have both monitor the same metric (`val_loss`) to avoid conflicting signals.

**16. Q: You train two models identically — same architecture, same data, same epochs. Model A uses augmentation, Model B does not. Model B has higher training accuracy but lower val_accuracy. Model A has lower training accuracy but higher val_accuracy. Why?**
A: Model A is less overfit. Augmentation acts as regularization — by presenting the model with varied views of the same training images, it prevents memorization of exact pixel patterns. The model must learn more general features (shapes, edges, lighting patterns) rather than specific pixel configurations. This reduces training accuracy (harder optimization) but improves generalization (higher val_accuracy). This is exactly what regularization techniques aim for.

**17. Q: What is TensorBoard's `histogram_freq=1` doing and why is it useful?**
A: It logs histograms of the weight values in each layer after every epoch. If a layer's weights are all near zero (dead layer) or have very high variance (exploding gradients), the histogram shows it immediately. Without this, you'd only see the loss/accuracy numbers and might not know WHY training is behaving oddly. Useful for debugging: if a deep layer's weights never change, you have a gradient vanishing problem there.

**18. Q: Why does ReduceLROnPlateau with `factor=0.2` reduce the LR to 20% (not reduce BY 20%)?**
A: `factor` is a multiplicative factor. `new_lr = old_lr × factor`. With `factor=0.2`: if LR was 0.001, it becomes 0.0002. This is a reduction TO 20% of the old value — an 80% decrease. A common mistake is thinking `factor=0.2` means "reduce by 20%" (which would give 0.0008). The parameter is named "factor" not "reduction" — it's always `new = old × factor`.

**19. Q: Your model achieves 95% training accuracy but 60% validation accuracy. Name three interventions and explain each.**
A: (1) **Data augmentation** — add augmentation to make training harder, forcing the model to learn general features instead of memorizing training examples. (2) **Dropout** — add `Dropout(0.5)` before the Dense layers; randomly kills neurons during training, preventing co-adaptation and overfitting. (3) **Get more data** — the fundamental fix; augmentation helps but real data is always better. (4) **Reduce model capacity** — fewer filters, shallower network; the model is too large relative to the training set.

---

## Common Misconceptions

**20. Q: What is the most common mistake when using EarlyStopping?**
A: Forgetting to set `restore_best_weights=True`. Without it, when training stops at epoch 30 (patience=5 after best at epoch 25), the model has the epoch-30 overfit weights, not the epoch-25 best weights. The user then evaluates and gets a confusingly low accuracy, even though the best model existed during training. Always set `restore_best_weights=True`. Also: confusing `patience` with "how many epochs to train" — patience is the maximum allowed consecutive stagnation, not the training duration.
