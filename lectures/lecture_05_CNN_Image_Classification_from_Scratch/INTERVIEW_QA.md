# Lecture 5 — Interview Questions: CNN Training Pipeline

---

## Foundational (asked at all levels)

**1. Q: Why do you rescale pixel values by 1/255 before feeding images into a CNN?**
A: Raw pixel values are in [0, 255]. If you feed these directly, activations in the first layer will be large (weights × ~200 = large numbers), which causes large gradients and unstable training. Rescaling to [0, 1] keeps activations numerically manageable and makes gradient descent converge faster and more reliably. Weight initializers (like He initialization) assume inputs are in a normalized range.

**2. Q: What is `binary_crossentropy` and when do you use it instead of `categorical_crossentropy`?**
A: Binary cross-entropy is `−[y log(p) + (1−y) log(1−p)]`. Use it when there are exactly 2 classes and the output layer has 1 neuron with sigmoid activation. Categorical cross-entropy is `−Σ y_i log(p_i)`. Use it when there are 3+ classes and the output layer has N neurons with softmax. If you have 2 classes but use 2 neurons with softmax, categorical cross-entropy works too, but 1 neuron + sigmoid is more common and slightly more efficient.

**3. Q: What is the purpose of `MaxPooling2D(2, 2)` in a CNN?**
A: It takes a 2×2 window and keeps only the maximum value, reducing spatial dimensions by half. This achieves two things: (1) translation invariance — small shifts in the input don't change which pool region has the max; (2) dimensionality reduction — fewer values to process in subsequent layers, reducing computation and parameters.

**4. Q: Why does `np.expand_dims(image, axis=0)` need to be called before inference?**
A: Keras always processes data in batches. The model was trained on tensors of shape `(batch_size, H, W, C)`. A single image has shape `(H, W, C)`. `expand_dims(..., axis=0)` adds the batch dimension, producing shape `(1, H, W, C)`, which the model can accept.

**5. Q: What is `flow_from_directory` doing under the hood?**
A: It scans the directory structure, infers class labels from subfolder names, builds a list of `(filepath, label)` pairs, and on each `next()` call, loads a batch of images, resizes them to `target_size`, applies transformations (rescale, augmentation), and returns a NumPy array of shape `(batch_size, H, W, C)` with corresponding labels.

**6. Q: What happens if you forget `shuffle=False` on the validation generator?**
A: The predictions and true labels become misaligned. When you call `test_generator.classes` after predicting, the generator's internal class list is in a fixed order, but the predictions were made on a shuffled order. You'll compute the confusion matrix comparing the wrong predictions to the wrong labels. Always set `shuffle=False` for validation and test generators.

**7. Q: What is the difference between `model.evaluate()` and `model.predict()`?**
A: `evaluate()` runs forward passes on a dataset and returns aggregate metrics (loss, accuracy) averaged across all batches — gives you a single number. `predict()` runs forward passes and returns the raw output of the final layer (probabilities, not class labels) for each sample — gives you per-sample outputs that you can then threshold or analyze.

---

## Intermediate (2-3 YOE level)

**8. Q: Why does the filter count increase through the layers (32 → 64 → 128) while spatial dimensions decrease?**
A: This is the "information funnel" design. Spatial dimensions carry location information; as you pool, you discard fine-grained location and retain what. To compensate for the reduced spatial resolution, you need more filters to represent the increasing vocabulary of abstract patterns. The total information volume `(H × W × C)` remains roughly constant: the model trades spatial resolution for representational richness.

**9. Q: The Dense layer after Flatten in a 4-block CNN on 150×150 input has ~5M parameters. Why is this a problem?**
A: Dense layers are fully connected: every neuron in the Flatten output connects to every neuron in the Dense layer. For a `9×9×128 = 10,368`-element flattened vector feeding into Dense(512), that's `10,368 × 512 + 512 = 5.3M` parameters in one layer. This is (a) slow to train, (b) prone to overfitting, (c) tied to a fixed input size (changing input size changes the flatten vector length, breaking the model). GAP solves all three.

**10. Q: How does Global Average Pooling eliminate the fully connected bottleneck?**
A: Instead of flattening a `(H, W, C)` tensor to `H×W×C` values, GAP computes the mean of each channel across all spatial positions, producing a `(C,)` vector regardless of input size. For a `7×7×128` tensor, GAP gives a 128-vector. The subsequent Dense layer is `Dense(N_classes)` with only `128 × N_classes + N_classes` parameters. GAP also makes the model spatially invariant — it doesn't matter where in the feature map an object appears, the average activation captures it.

**11. Q: What does the training history tell you about overfitting?**
A: Compare `accuracy` vs `val_accuracy` curves. If training accuracy keeps rising while validation accuracy plateaus or drops, the model is overfitting — memorising training examples rather than learning general patterns. The epoch where the gap starts widening is the point of overfitting. In practice, you use early stopping: monitor `val_loss` and stop training when it stops improving for N epochs.

**12. Q: Why do early Conv2D filters learn edge detectors even without being explicitly programmed to?**
A: Because the loss function is differentiable all the way back to the first layer's weights. During training, the network discovers that detecting edges in the input is universally useful for downstream classification — edges mark object boundaries, texture transitions, and shape outlines. Gradient descent finds this solution independently because edge-detecting kernels minimise the cross-entropy loss more effectively than random kernels.

**13. Q: What is a confusion matrix and why is it more informative than accuracy for imbalanced datasets?**
A: A confusion matrix shows the full breakdown of predictions: TP, TN, FP, FN. Accuracy = (TP + TN) / total. If 90% of your data is class A, a model predicting class A always achieves 90% accuracy with 0% recall on class B. The confusion matrix immediately shows the FP and FN rates per class, revealing systematic failures that aggregate accuracy hides. In self-driving, missing a pedestrian (FN) is catastrophically worse than a false positive, so you'd optimize recall over accuracy.

**14. Q: What is the purpose of `validation_split` in `ImageDataGenerator` vs having a separate val folder?**
A: `validation_split=0.2` automatically holds out the last 20% of filenames in each class (sorted alphabetically) for validation, without moving files. A separate val folder gives you full control over which samples are held out, allows proper stratification, and prevents data leakage from augmentation (augmented views of training images could end up in validation with file-based split). For production work, always use a separate test set prepared before any analysis.

---

## Advanced / Tricky

**15. Q: You trained a model on 150×150 images. Can you use it to run inference on a 300×300 image?**
A: It depends on the architecture. A model ending with `Flatten → Dense` cannot — the Flatten output size depends on spatial dimensions, so changing input size changes the vector length, breaking the Dense layer. A model ending with `GAP → Dense` can — GAP averages over all spatial positions, producing a fixed-size vector regardless of input H×W. This is one of the main reasons to prefer GAP.

**16. Q: Why should you call `test_generator.reset()` before `model.predict()`?**
A: A generator maintains an internal pointer (index) to the current batch. If you've already called `next(generator)` (e.g., for visualization), the pointer is mid-way through the dataset. `reset()` sets it back to position 0, ensuring you generate predictions for all samples starting from the first one, in the correct order to match `test_generator.classes`.

**17. Q: What is the difference between `class_mode='binary'` and `class_mode='categorical'` in `flow_from_directory`?**
A: `'binary'` returns labels as a 1D array of 0s and 1s (one value per sample), matching a single sigmoid output neuron. `'categorical'` returns one-hot encoded labels as a 2D array (e.g., `[0, 1, 0, 0]` for class 2 of 4), matching a softmax output. Using the wrong class_mode causes shape mismatches between labels and model output.

**18. Q: Feature map visualization shows some maps that are almost entirely black (near-zero activation). Why?**
A: Those filters did not detect their target pattern anywhere in this specific image. Either: (a) the filter specialises in a pattern absent from this image, (b) the filter is "dead" — it learned weights that always produce negative pre-activations, which ReLU clips to 0. Dead filters in deeper layers often indicate a learning rate that was too high early in training, or insufficient data diversity.

**19. Q: A colleague says "just increase epochs to get higher accuracy." Why is this wrong?**
A: Increasing epochs without regularisation leads to overfitting. After the optimal point, training accuracy keeps rising while validation accuracy decreases (or plateaus). The model memorises the training set rather than learning generalisable features. Solutions include early stopping, data augmentation, dropout, L2 regularisation, or getting more data — not simply training longer.

---

## Common Misconceptions

**20. Q: What is the most common misunderstanding about `model.predict()` output?**
A: Students assume `predict()` returns class labels (0 or 1). It returns the raw output of the final layer — for sigmoid, this is a float in [0, 1] representing *probability of class 1*. You must manually threshold: `(predictions > 0.5).astype(int)` to get class labels. For softmax with N classes, you must `np.argmax(predictions, axis=1)` to get the predicted class index. Forgetting this step and using raw probabilities as class labels causes subtle bugs where your "accuracy" numbers make no sense.
