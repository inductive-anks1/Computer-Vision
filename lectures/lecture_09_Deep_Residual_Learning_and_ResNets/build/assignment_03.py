# Lecture 09 — Assignment 3: Pipeline — Build modules/backbone_v3.py
# Task: ResNet-50 TL backbone with 3 self-driving task modes (scene/pedestrian/condition).
# This is the best backbone in the pipeline — replaces/upgrades backbone_v2 (VGG).
# Prior: Lectures 5+8 (backbone interfaces), Lecture 6 (augmentation)
# Required metric: 3 val_accuracies + backbone_v2 vs backbone_v3 comparison

# ─────────────────────────────────────────────────────────────────────────────
# First: create modules/backbone_v3.py following the interface contract below.
# Then run this script to verify all 3 task modes work.
# ─────────────────────────────────────────────────────────────────────────────

# modules/backbone_v3.py interface:
#
# from tensorflow.keras.applications import ResNet50
# from tensorflow.keras import layers, models
# import tensorflow as tf, numpy as np, cv2
#
# class ResNetDrivingBackbone:
#     TASK_CONFIGS = {
#         'scene':      {'classes': ['day_highway','day_city','night','parking'], 'n': 4},
#         'pedestrian': {'classes': ['not_pedestrian','pedestrian'],              'n': 2},
#         'condition':  {'classes': ['clear','rain','fog','night'],               'n': 4},
#     }
#
#     def __init__(self, task='scene', fine_tune_from=140):
#         self.task = task
#         self.fine_tune_from = fine_tune_from
#         self.n_classes = self.TASK_CONFIGS[task]['n']
#         self.class_names = self.TASK_CONFIGS[task]['classes']
#         self.model = None
#         self.base_model = None
#         self.INPUT_SHAPE = (224, 224, 3)
#
#     def build_model(self):
#         self.base_model = ResNet50(weights='imagenet', include_top=False,
#                                    input_shape=self.INPUT_SHAPE)
#         self.base_model.trainable = False
#         inputs = tf.keras.Input(shape=self.INPUT_SHAPE)
#         x = layers.Rescaling(1./255)(inputs)
#         x = self.base_model(x, training=False)
#         x = layers.GlobalAveragePooling2D()(x)
#         x = layers.Dense(256, activation='relu')(x)
#         x = layers.Dropout(0.5)(x)
#         outputs = layers.Dense(self.n_classes, activation='softmax')(x)
#         self.model = models.Model(inputs, outputs, name=f'ResNet50-{self.task}')
#         self.model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
#                            loss='sparse_categorical_crossentropy', metrics=['accuracy'])
#         return self.model
#
#     def enable_fine_tuning(self):
#         self.base_model.trainable = True
#         for layer in self.base_model.layers[:self.fine_tune_from]:
#             layer.trainable = False
#         self.model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
#                            loss='sparse_categorical_crossentropy', metrics=['accuracy'])
#
#     def train(self, X, y, epochs_head=10, epochs_ft=10, validation_split=0.2):
#         from tensorflow.keras.callbacks import EarlyStopping
#         cb = [EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
#         h1 = self.model.fit(X, y, epochs=epochs_head, validation_split=validation_split,
#                             batch_size=16, callbacks=cb, verbose=1)
#         if epochs_ft > 0:
#             self.enable_fine_tuning()
#             h2 = self.model.fit(X, y, epochs=epochs_ft, validation_split=validation_split,
#                                 batch_size=16, callbacks=cb, verbose=1)
#             return h1, h2
#         return h1, None
#
#     def predict(self, bgr_image):
#         rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
#         resized = cv2.resize(rgb, (224, 224))
#         batch = np.expand_dims(resized.astype(np.float32), axis=0)  # Rescaling is inside model
#         probs = self.model.predict(batch, verbose=0)[0]
#         idx = np.argmax(probs)
#         return {'class': self.class_names[idx], 'confidence': float(probs[idx]),
#                 'task': self.task, 'all_probs': {c:float(p) for c,p in zip(self.class_names,probs)}}
#
#     def save(self, path): self.model.save(path)
#     def load(self, path): self.model = tf.keras.models.load_model(path)

# ─────────────────────────────────────────────
# Test runner
# ─────────────────────────────────────────────

import numpy as np
import os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))
os.makedirs("checkpoints", exist_ok=True)

from modules.backbone_v3 import ResNetDrivingBackbone

# ─────────────────────────────────────────────
# Synthetic datasets for all 3 tasks
# ─────────────────────────────────────────────

def make_scene_data(n=60, size=224):
    results = []
    for cls_idx in range(4):
        imgs = np.random.randint(50+cls_idx*40, 100+cls_idx*40, (n,size,size,3), dtype=np.uint8)
        if cls_idx==0: imgs[:,size//2-4:size//2+4,:,:]=210
        elif cls_idx==2: imgs=np.random.randint(5,50,(n,size,size,3),dtype=np.uint8)
        results.append(imgs)
    return np.concatenate(results), np.concatenate([np.full(n,i,dtype=np.int32) for i in range(4)])

def make_pedestrian_data(n=80, size=224):
    neg = np.random.randint(50, 180, (n, size, size, 3), dtype=np.uint8)  # no pedestrian
    pos = np.random.randint(30, 80, (n, size, size, 3), dtype=np.uint8)  # pedestrian (darker)
    pos[:, size//4:3*size//4, size//3:2*size//3, :] = np.random.randint(100,200,(n,size//2,size//3,3),dtype=np.uint8)
    X = np.concatenate([neg, pos])
    y = np.array([0]*n + [1]*n, dtype=np.int32)
    idx = np.random.permutation(len(X)); return X[idx], y[idx]

def make_condition_data(n=80, size=224):
    clear = np.random.randint(140,200,(n,size,size,3),dtype=np.uint8)
    rain  = np.random.randint(60,120,(n,size,size,3),dtype=np.uint8)
    for i in range(n):
        for _ in range(25):
            x=np.random.randint(0,size); y0,y1=np.random.randint(0,size//2),np.random.randint(size//2,size)
            rain[i,y0:y1,x,:]=np.random.randint(160,210,3,dtype=np.uint8)
    fog   = np.clip(np.random.randint(100,160,(n,size,size,3)).astype(np.float32)*0.4 + np.full((n,size,size,3),230,dtype=np.float32)*0.6,0,255).astype(np.uint8)
    night = np.random.randint(5,40,(n,size,size,3),dtype=np.uint8)
    X = np.concatenate([clear,rain,fog,night])
    y = np.concatenate([np.full(n,i,dtype=np.int32) for i in range(4)])
    idx = np.random.permutation(len(X)); return X[idx], y[idx]

# ─────────────────────────────────────────────
# Train and evaluate all 3 task modes
# ─────────────────────────────────────────────

tasks = [
    ('scene',      make_scene_data,       'checkpoints/backbone_v3_scene.h5'),
    ('pedestrian', make_pedestrian_data,  'checkpoints/backbone_v3_pedestrian.h5'),
    ('condition',  make_condition_data,   'checkpoints/backbone_v3_condition.h5'),
]

results = {}

for task_name, data_fn, ckpt_path in tasks:
    print(f"\n{'='*50}\nTask: {task_name.upper()}\n{'='*50}")
    X_task, y_task = data_fn()
    X_task = X_task.astype(np.float32)  # backbone_v3 has Rescaling inside

    clf = ResNetDrivingBackbone(task=task_name, fine_tune_from=140)
    clf.build_model()

    total = clf.model.count_params()
    trainable = sum(np.prod(v.shape) for v in clf.model.trainable_variables)
    print(f"Total params: {total:,} | Trainable (head): {trainable:,}")

    h1, h2 = clf.train(X_task, y_task, epochs_head=8, epochs_ft=8, validation_split=0.2)

    stage1_val = max(h1.history['val_accuracy'])
    stage2_val = max(h2.history['val_accuracy']) if h2 else stage1_val
    results[task_name] = dict(stage1=stage1_val, stage2=stage2_val,
                               total_params=total, trainable_params=trainable)
    print(f"Stage1 best: {stage1_val:.4f} | Stage2 best: {stage2_val:.4f}")

    clf.save(ckpt_path)
    print(f"Saved: {ckpt_path}")

    # Run inference on a test image
    test_img = data_fn(n=1)[0][0].astype(np.uint8)
    test_bgr = test_img[:,:,::-1]  # RGB→BGR for predict()
    result = clf.predict(test_bgr)
    print(f"Inference: {result['class']} ({result['confidence']:.4f})")

# ─────────────────────────────────────────────
# Print final comparison
# ─────────────────────────────────────────────

print("\n" + "="*75)
print(f"{'Task':<15}|{'Stage1 Val':>12}|{'Stage2 Val':>12}|{'Trainable':>12}")
print("-"*75)
for task_name, r in results.items():
    print(f"{task_name:<15}|{r['stage1']:>12.4f}|{r['stage2']:>12.4f}|{r['trainable_params']:>12,}")
print("="*75)

# Compare scene task: backbone_v2 vs backbone_v3
try:
    from modules.backbone_v2 import VGGDrivingClassifier
    v2 = VGGDrivingClassifier(); v2.load('checkpoints/backbone_v2.h5')
    X_scene, y_scene = make_scene_data()
    sp = int(0.8*len(X_scene))
    _, v2_acc = v2.model.evaluate(X_scene[sp:].astype(np.float32)/255.0, y_scene[sp:], verbose=0)
    print(f"\nScene task comparison:")
    print(f"  backbone_v2 (VGG16 TL): val_acc = {v2_acc:.4f}")
    print(f"  backbone_v3 (ResNet50 TL): val_acc = {results['scene']['stage2']:.4f}")
    print(f"  Improvement: {results['scene']['stage2'] - v2_acc:+.4f}")
except Exception as e:
    print(f"\nbackbone_v2 comparison skipped: {e}")

# ─────────────────────────────────────────────
# REQUIRED OUTPUT FOR DONE.md:
# Table with stage1/stage2 val_acc for all 3 tasks
# backbone_v2 vs backbone_v3 comparison for scene task
# Which task was hardest? (lowest val_acc)
# ─────────────────────────────────────────────
