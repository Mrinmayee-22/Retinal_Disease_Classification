# Retinal Disease Classification with Grad-CAM Explainability

AI-powered diabetic retinopathy severity grading system with EfficientNetB4 transfer learning and Grad-CAM visual explanations. **Model is fully trained and ready to deploy.**

- **Input:** Retinal fundus image (PNG/JPG)
- **Output:** Grade prediction (0–4) + confidence scores + Grad-CAM heatmap
- **Architecture:** EfficientNetB4 + custom 5-class head + Grad-CAM explainability
- **Data:** APTOS 2019 diabetic retinopathy dataset (3,662 images, 5 severity grades)

---

## Project Structure

```
retinal_v2/
│
├── config.py                          ← Central config (paths, hyperparams, labels)
├── run.py                             ← Pipeline orchestrator (requires retraining)
│
├── src/                               ← Training pipeline (optional to re-run)
│   ├── setup_project.py               ├─ Step 0: folder setup, dataset validation
│   ├── 01_eda.py                      ├─ Step 1: EDA, class weights computation
│   ├── 02_preprocess.py               ├─ Step 2: CLAHE preprocessing, train/val/test split
│   ├── 02b_cyclegan_generate.py       ├─ Step 2b: optional CycleGAN synthesis
│   ├── 02c_stylegan_generate.py       ├─ Step 2c: optional StyleGAN synthesis
│   ├── 03_train.py                    ├─ Step 3: transfer learning (2-phase)
│   └── 04_evaluate.py                 └─ Step 4: metrics, confusion matrix, Grad-CAM
│
├── app/
│   └── streamlit_app.py               ← **Streamlit inference UI (READY TO USE)**
│
├── data/
│   ├── raw/
│   │   ├── train_images/              (APTOS 2019 images - for reference)
│   │   └── train.csv                  (APTOS 2019 labels - for reference)
│   └── processed/                     (preprocessed images by split + grade)
│
├── models/
│   ├── trained_model/
│   │   ├── best_model.keras           ← **Trained model (ready for inference)**
│   │   └── best_model.h5              (alternative format)
│   └── checkpoints/
│
├── outputs/
│   ├── plots/                         ← EDA and training visualizations
│   ├── confusion_matrix/              ← Test set confusion matrix
│   ├── gradcam_results/               ← Grad-CAM heatmap examples
│   ├── training_history.pkl           ← Training metrics per epoch
│   ├── test_predictions.pkl           ← Test set y_true, y_pred, y_prob
│   ├── eda_stats.pkl                  ← EDA summary statistics
│   ├── train_val_test_split.pkl       ← Dataset splits (cached)
│   └── class_weights.pkl              ← Computed class weights
│
├── backup/                            ← Model backups with timestamps
├── MODEL_BACKUP_RESTORE_GUIDE.md      ← How to backup and restore
├── requirements.txt                   ← Python dependencies
├── PROJECT_EXPLANATION.md             ← Detailed architecture & tech stack
└── README.md                          ← This file
```

---

## 🚀 Quick Start — Run Streamlit App (Model Already Trained)

```bash
# 1. Activate virtual environment
source venv/bin/activate              # Mac/Linux
venv\Scripts\activate                 # Windows CMD
.\venv\Scripts\Activate.ps1           # Windows PowerShell

# 2. Ensure dependencies installed (one-time)
pip install -r requirements.txt

# 3. Launch the inference app
streamlit run app/streamlit_app.py
```

**Opens at:** http://localhost:8501

**Features:**
- Upload retinal fundus image (PNG/JPG)
- Instant grade prediction (0–4) + confidence per class
- Grad-CAM heatmap showing which regions influenced the prediction
- Toggle CLAHE preprocessing + adjust heatmap opacity
- Try demo samples from test set

**That's it — no retraining needed. Model is production-ready.**

---

## Why `.py` Files Instead of Notebooks?

- Run from terminal — no Jupyter required
- Resume from any step without rerunning previous ones (pickle caching)
- Easier to debug with real stack traces
- Importable functions shared across scripts via `config.py`
- Production-ready code structure

## What Is Actually Used In Code?

This is the quickest way to align the README with the implementation.

- **Backbone:** EfficientNetB4 preset trained on ImageNet
- **Input:** 384×384 RGB images
- **Classes:** 5 grades (0 = No DR, 4 = Proliferative DR)
- **Preprocessing:** Resize + CLAHE on LAB L-channel
- **Imbalance handling:** Oversampling + scaled class weights + focal loss + ordinal penalty
- **Regularization:** Dropout, batch normalization, early stopping, ReduceLROnPlateau
- **Augmentation:** Rotation, flip, zoom, brightness, MixUp, CutMix
- **Optional synthetic:** CycleGAN and StyleGAN folder-based augmentation
- **Evaluation:** Test-time augmentation (TTA) + optional ensemble
- **Explainability:** Grad-CAM on last convolutional layer
- **UI:** Streamlit app with inference + explanation (ready to use)

---

## Retraining (Optional)

If you want to retrain with different hyperparameters or your own dataset:

```bash
# Retrain only (clear model, rerun step 3)
python run.py --retrain

# Full pipeline from scratch
python run.py --fresh

# Retrain with optional synthetic augmentation
python run.py --retrain --cyclegan
python run.py --retrain --stylegan

# Run individual steps
python run.py --step 0    # setup
python run.py --step 1    # EDA + class weights
python run.py --step 2    # preprocessing + split
python run.py --step 3    # training
python run.py --step 4    # evaluation + Grad-CAM
```

---

## Quick Start (Complete Setup in 5 Commands)

```bash
# 1. Clone / extract project
cd retinal_disease_project

# 2. Create virtual environment
python -m venv retinal_env
source retinal_env/bin/activate       # Mac/Linux
retinal_env\Scripts\activate          # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset (see Dataset section below)
# Place train_images/ and train.csv in data/raw/

# 5. Run the full pipeline
python run.py
```

That's it. The pipeline runs setup + 4 core stages (steps 0 to 4), and each stage reuses caches when available.

---

## Dataset Setup

### Download APTOS 2019 from Kaggle

**Step 1 — Accept competition rules (required)**
Go to: https://www.kaggle.com/competitions/aptos2019-blindness-detection/data
Click the competition rules link → scroll down → "I Understand and Accept"

**Step 2 — Download via Kaggle CLI (fastest)**
```bash
# Install kaggle CLI
pip install kaggle

# Place your kaggle.json API token:
# Mac/Linux: ~/.kaggle/kaggle.json
# Windows:   C:\Users\YOU\.kaggle\kaggle.json

# Download
kaggle competitions download -c aptos2019-blindness-detection
unzip aptos2019-blindness-detection.zip -d data/raw/
```

**Step 3 — Verify**
```
data/raw/
├── train_images/     ← 3,662 PNG files
└── train.csv         ← id_code, diagnosis columns
```

**Files you need:**
| File | Size | Required? |
|------|------|-----------|
| `train_images.zip` | ~3.4 GB | Yes |
| `train.csv` | <1 MB | Yes |
| `test_images.zip` | ~1.8 GB | No (no labels) |

---

## Running Individual Steps

```bash
python run.py --step 0    # setup folders
python run.py --step 1    # EDA + class weights
python run.py --step 2    # preprocessing + split
python run.py --step 3 --cyclegan   # run CycleGAN generation, then training
python run.py --step 3 --stylegan   # run StyleGAN orchestration, then training
python run.py --step 3    # training
python run.py --step 4    # evaluation + Grad-CAM

python run.py --fresh     # clear all caches, retrain everything
python run.py --retrain   # clear model/training artifacts, rerun step 3
python run.py --cyclegan  # full pipeline + CycleGAN synthesis before training
python run.py --stylegan  # full pipeline + StyleGAN synthesis before training
python run.py --cyclegan --stylegan  # run both synthesis steps before training
```

StyleGAN synthetic support:
- Place generated images in data/synthetic/stylegan/<grade>/
- Enable/disable with USE_STYLEGAN_AUG in config.py
- Control max per grade with STYLEGAN_MAX_PER_CLASS in config.py
- Optional external generator command in STYLEGAN_GENERATE_COMMAND

Or run scripts directly:
```bash
python src/setup_project.py
python src/01_eda.py
python src/02_preprocess.py
python src/02b_cyclegan_generate.py
python src/02c_stylegan_generate.py
python src/03_train.py
python src/04_evaluate.py
```

---

## Pickle Cache System

Every script saves its results to `.pkl` files in `outputs/`. On the next run, the results are loaded instantly — no recomputation.

| PKL file | Saved by | Contains |
|----------|----------|----------|
| `eda_stats.pkl` | `01_eda.py` | class counts, image stats |
| `class_weights.pkl` | `01_eda.py` | raw + scaled class weights |
| `train_val_test_split.pkl` | `02_preprocess.py` | oversampled DataFrames |
| `training_history.pkl` | `03_train.py` | accuracy/loss per epoch |
| `test_predictions.pkl` | `03_train.py` | y_true, y_pred, y_prob |

**To force a re-run of a specific step:**
```bash
# Option A (cross-platform): rerun only training artifacts via pipeline
python run.py --retrain

# Option B (manual): delete a specific cache then rerun the step
# Linux/Mac
rm outputs/training_history.pkl
# Windows PowerShell
Remove-Item outputs/training_history.pkl
python src/03_train.py

# Or clear everything
python run.py --fresh
```

---

## Launch the Demo App

```bash
streamlit run app/streamlit_app.py
```

Opens at: http://localhost:8501

Features:
- Upload any retinal fundus image
- See grade prediction + confidence per class
- Grad-CAM overlay showing model attention
- Toggle CLAHE preprocessing + heatmap opacity
- Demo images loaded from test set

---

## Configuring the Project

All settings are in `config.py`. Key values to adjust:

```python
# Reduce these if training is too slow on CPU
CFG.BATCH_SIZE     = 8      # lower for CPU / low VRAM
CFG.PHASE1_EPOCHS  = 15     # try 8-12 on CPU
CFG.PHASE2_EPOCHS  = 30     # try 10-15 on CPU

# Unfreeze more layers for better accuracy (but slower)
CFG.UNFREEZE_LAYERS = 50    # top N EfficientNetB4 layers

# Learning rates
CFG.PHASE1_LR = 5e-4        # head training
CFG.PHASE2_LR = 1e-5        # fine-tuning (must be low)

# Evaluation behavior
CFG.USE_TTA_EVAL = True
CFG.USE_ENSEMBLE_EVAL = True
```

---

## Output Files

After running the full pipeline:

```
outputs/
├── plots/
│   ├── 01_class_distribution.png
│   ├── 02_sample_images.png
│   ├── 03_image_properties.png
│   ├── 04_class_weights.png
│   ├── 05_clahe_comparison.png
│   ├── 09_training_history.png
│   └── 10_per_class_metrics.png
├── confusion_matrix/
│   └── 11_confusion_matrix.png
├── gradcam_results/
│   ├── gradcam_grade0.png
│   ├── gradcam_grade1.png
│   ├── gradcam_grade2.png
│   ├── gradcam_grade3.png
│   ├── gradcam_grade4.png
│   └── 12_gradcam_all_grades.png
├── classification_report.txt
├── class_weights.json
└── training_summary.json
```

---

## Model Specifications

| Property | Value |
|----------|-------|
| **Backbone** | EfficientNetB4 (ImageNet pretrained, 19M params) |
| **Input Size** | 384×384×3 RGB |
| **Output** | 5 softmax logits (grades 0–4) |
| **Head Architecture** | GAP → Dense(768) + BN + Drop(0.5) → Dense(384) + BN + Drop(0.4) → Dense(5) |
| **Training Phases** | Phase 1 (head only, 15 epochs, 5e-4 LR) → Phase 2 (fine-tune 50 layers, 30 epochs, 1e-5 LR) |
| **Loss** | Weighted focal loss + ordinal penalty (λ=0.15) |
| **Metrics** | Micro/macro accuracy, per-class recall, F1, confusion matrix |
| **Inference Time** | ~200ms per image (with TTA) |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'tensorflow'` | `pip install -r requirements.txt` |
| Model not found error in Streamlit | Run `python run.py --step 3` to train, or check `models/trained_model/best_model.keras` exists |
| Streamlit app loads slowly on first run | Normal — model loading and caching on first call. Subsequent runs are instant |
| Model always predicts Grade 0 | Increase `PHASE1_EPOCHS` to 20, lower `PHASE2_LR` to 1e-6, increase `ORDINAL_LAMBDA` to 0.2 |
| Out of memory error during training | Set `CFG.BATCH_SIZE = 4` in config.py and retrain |
| Too slow on CPU | Set `PHASE1_EPOCHS=8`, `PHASE2_EPOCHS=10`, `CFG.BATCH_SIZE=4` |
| `train.csv` not found | Place APTOS 2019 dataset in `data/raw/train.csv` and `data/raw/train_images/` |
| Data not loading warning in setup | Run `python src/setup_project.py` to validate dataset and folder structure |
| Val accuracy drops sharply in Phase 2 | Learning rate too high — reduce `PHASE2_LR` to 1e-6 or 1e-7 |
| Grad-CAM heatmap appears blank | Verify model loaded correctly; try with higher confidence predictions |

---

## Dependencies

**Python 3.8+**

Core packages installed via `requirements.txt`:

| Package | Version | Purpose |
|---------|---------|---------|
| tensorflow | 2.16.2 | Deep learning framework (training + inference) |
| opencv-python | 4.10.0.84 | Image I/O, resize, CLAHE preprocessing |
| numpy | 1.26.4 | Fast numerical operations |
| pandas | 2.2.2 | DataFrames for splits and metadata |
| scikit-learn | 1.5.1 | Metrics, class weight computation |
| streamlit | 1.36.0 | Web UI for interactive inference |
| matplotlib | 3.8.4 | Plotting training history, confusion matrix |
| seaborn | 0.13.2 | Statistical visualization (heatmaps) |
| tqdm | 4.65.0 | Progress bars for loops |
| Pillow | 10.4.0 | Alternative image I/O |
| kaggle | 1.5.16 | Optional: Kaggle dataset download CLI |

Install all:
```bash
pip install -r requirements.txt
```

---

## Dataset

Uses **APTOS 2019 Blindness Detection** dataset from Kaggle.

### Dataset Composition

- **Total images:** 3,662 training + 1,928 test (unlabeled)
- **Severity grades:** 5 (0 to 4)
- **Image format:** PNG, variable resolution
- **Class imbalance:**
  - Grade 0 (No DR): 1,805 images (49%) ← majority
  - Grade 1 (Mild): 370 images (10%)
  - Grade 2 (Moderate): 999 images (27%) 
  - Grade 3 (Severe): 193 images (5%) ← minority
  - Grade 4 (Proliferative): 295 images (8%)

### Handling Imbalance

The pipeline addresses this through:
1. **Oversampling:** Minority classes duplicated in training set
2. **Class weights:** Rare classes penalize loss more heavily
3. **Focal loss:** Reduces loss for easy correct predictions
4. **Ordinal penalty:** Respects grade ordering
5. **Stratified split:** Preserves distribution across splits
6. **Optional synthetic:** CycleGAN/StyleGAN augmentation

### Download (for retraining)

```bash
# Set up Kaggle CLI
# 1. Get kaggle.json from https://www.kaggle.com/settings/account
# 2. Place it in ~/.kaggle/kaggle.json (Linux/Mac) or C:\Users\YOU\.kaggle\kaggle.json (Windows)

kaggle competitions download -c aptos2019-blindness-detection
unzip aptos2019-blindness-detection.zip -d data/raw/
```

**Structure after download:**
```
data/raw/
├── train_images/      ← 3,662 PNG files
├── train.csv          ← id_code, diagnosis columns
└── test_images/       ← 1,928 test images (no labels)
```

---

## Model Backup and Restore

See [MODEL_BACKUP_RESTORE_GUIDE.md](MODEL_BACKUP_RESTORE_GUIDE.md) for detailed commands to:
- Create timestamped backup + zip
- Restore from folder or zip
- Verify restored model works

Quick:
```bash
# Create backup
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$backupDir = "backup/model_backup_$ts"
New-Item -ItemType Directory -Path (Join-Path $backupDir "models/trained_model") -Force
Copy-Item "models/trained_model/*" (Join-Path $backupDir "models/trained_model") -Force
Compress-Archive -Path (Join-Path $backupDir "*") -DestinationPath "backup/model_backup_$ts.zip" -Force
```

Everything you need to answer viva questions confidently.

---

## Core Concepts

### What is the problem you are solving?

This is a **multi-class image classification** problem. Given a retinal fundus photograph, the model must assign one of 5 diabetic retinopathy severity grades (0 = No DR, 4 = Proliferative DR). This is clinically important because early detection prevents blindness — Grade 3 and 4 require urgent treatment but are rare and hard to detect manually at scale.

---

### What is Transfer Learning? Why use it here?

Transfer learning reuses a model trained on a large dataset (ImageNet — 1.2 million images, 1000 classes) and adapts it to a new task.

**How it works:**
1. Take EfficientNetB4 pretrained on ImageNet
2. Remove its final 1000-class head
3. Add a new 5-class head for our task
4. Phase 1: Freeze all base layers, train only the new head
5. Phase 2: Unfreeze top layers, fine-tune with low learning rate

**Why use it for APTOS (only 3,662 images)?**
- Training EfficientNetB4 from scratch needs millions of images
- ImageNet weights already encode useful features: edges, textures, shapes
- Transfer learning reaches good accuracy in much fewer epochs
- Prevents overfitting on a small dataset

**Key idea:** instead of learning all backbone weights from scratch, Phase 1 only trains the new classifier head. Phase 2 fine-tunes only the top EfficientNetB4 layers with a very low LR so the pretrained features are adapted without being destroyed.

---

### Why EfficientNetB4 over ResNet50?

| Property | EfficientNetB4 | ResNet50 |
|----------|---------------|----------|
| Parameters | ~19M | ~25M |
| ImageNet top-1 accuracy | 83%+ | 76.0% |
| Scaling approach | Compound (width + depth + resolution) | Only depth |
| Medical imaging performance | Better | Good |

EfficientNetB4 uses **compound scaling** — it scales width, depth, and input resolution together using a fixed ratio. This is more efficient than just making the network deeper (ResNet approach). For retinal images where small lesions appear at multiple scales, this multi-scale representation is especially useful.

---

### What is Class Imbalance? How did you handle it?

**The problem:**
- Grade 0 (No DR): 1,805 images = 49% of dataset
- Grade 3 (Severe): 193 images = 5% of dataset

Without intervention, the model learns to always predict Grade 0 and achieves 49% "accuracy" by doing nothing useful. This is the hardest part of this project.

**Three fixes applied:**

**1. Oversampling** (`src/02_preprocess.py`)
Minority class images are repeated until all 5 grades have equal counts in the training DataFrame. The model sees equal numbers of every grade each epoch.

**2. Scaled class weights** (`src/01_eda.py`)
```python
# sklearn computes base weights
raw_weights = compute_class_weight('balanced', classes, y_train)
# Amplify minority weights further
scaled = {k: v * (1 + v/max_w) for k, v in raw_weights.items()}
```
These are passed to `model.fit(class_weight=scaled)` — they scale the loss contribution of each sample.

**3. Focal loss** (`src/03_train.py`)
```
FL(p_t) = -(1 - p_t)^γ * log(p_t)
```
Where `γ=2`. The `(1 - p_t)^2` factor:
- Shrinks loss for easy examples (Grade 0 that model already classifies correctly)
- Keeps loss large for hard examples (rare grades the model misclassifies)
- Directly addresses the model being "lazy" and confident about Grade 0

---

### How does Grad-CAM work? (Most Important)

**Grad-CAM = Gradient-weighted Class Activation Mapping**

It answers: *which regions of the image most influenced the prediction?*

**Step by step:**

1. **Forward pass** — run image through model, get the last convolutional layer's feature maps and the softmax prediction

2. **Compute gradients** — using `tf.GradientTape`, compute ∂(class score) / ∂(feature maps). This tells us how much each feature map channel affects the prediction for a specific class.

3. **Global average pooling of gradients** — average gradients across spatial dimensions → importance weight per channel α_k
```
α_k = (1/Z) Σ_ij  ∂y^c / ∂A^k_ij
```

4. **Weighted sum** — multiply feature maps by their importance weights and sum:
```
L_Grad-CAM = ReLU( Σ_k α_k * A^k )
```
ReLU keeps only positive influences (regions that increase the class score).

5. **Overlay** — resize heatmap to input image size, apply colour map (blue=low, red=high), blend with original

**Why ReLU?** We only care about features that positively influence the prediction. Negative gradients (features that suppress the prediction) are less interpretable for explanation purposes.

**Why the last conv layer?** It has the highest-level semantic features while still retaining spatial information. Earlier layers are too fine-grained (edges, textures with no semantic meaning). The final layer before pooling is the best trade-off.

**Why does this matter in healthcare?**
A model that can't explain its reasoning cannot be deployed in clinical settings. Grad-CAM lets clinicians verify that the model focuses on medically relevant features (microaneurysms, haemorrhages, neovascularisation near the optic disc) rather than image artefacts (brightness gradients, borders).

---

### What is CLAHE? Why use it for retinal images?

**CLAHE = Contrast Limited Adaptive Histogram Equalization**

Standard histogram equalisation enhances contrast globally — it can over-amplify noise in already bright regions. CLAHE divides the image into tiles (8×8 grid) and equalises each tile's histogram independently, with a clip limit to prevent amplification of noise.

Applied on the L channel of LAB colour space:
- LAB separates luminance (L) from colour (A, B channels)
- Equalising only L preserves natural colour while boosting structural contrast
- Microaneurysms and exudates become more visible without colour distortion

---

### What is Softmax? What does the output mean?

Softmax converts raw logits into a probability distribution over 5 classes:
```
softmax(z_i) = exp(z_i) / Σ_j exp(z_j)
```
Properties:
- All outputs are in [0, 1]
- All outputs sum to 1
- The predicted class is `argmax(softmax output)`

For example, output `[0.02, 0.05, 0.08, 0.15, 0.70]` means the model is 70% confident this is Grade 4 (Proliferative DR).

---

### What is Categorical Cross-Entropy? What is Focal Loss?

**Cross-Entropy:**
```
CE = -Σ y_true * log(y_pred)
```
Treats all wrong predictions equally regardless of confidence.

**Focal Loss:**
```
FL = -(1 - p_t)^γ * log(p_t)
```
- When the model is correct and confident (p_t → 1): `(1-p_t)^2 ≈ 0` → loss ≈ 0
- When the model is wrong (p_t → 0): `(1-p_t)^2 ≈ 1` → loss = full cross-entropy

This makes the model focus training effort on hard, misclassified examples — directly addressing the class imbalance problem where the model becomes lazily confident about the majority class (Grade 0).

---

### Why two training phases?

**Phase 1 — Head only (base frozen):**
- Trains only the 3 dense layers (head) we added
- Base remains at ImageNet weights — acts as pure feature extractor
- Learning rate: 5e-4 (still aggressive enough for the new head, but safer than full-network training)
- Purpose: Get the head to a good starting point quickly

**Phase 2 — Fine-tuning (top layers unfrozen):**
- Unlocks the top `UNFREEZE_LAYERS` layers of EfficientNetB4
- Learning rate: 1e-5 in the code (must be very low — otherwise destroys pretrained weights)
- Purpose: Let base model adapt high-level features to retinal images
- Lower layers (edges, textures) remain frozen — they generalise well

**Why can't you just train everything from the start?**
With a random head and full gradients flowing through all layers, the large LR required to train the head from random initialisation would destroy the carefully pretrained base weights.

---

### What evaluation metrics did you use?

| Metric | Formula | When to use |
|--------|---------|-------------|
| Accuracy | Correct / Total | Baseline only — misleading with imbalance |
| Precision | TP / (TP + FP) | When false positives are costly |
| Recall | TP / (TP + FN) | When false negatives are costly (healthcare) |
| F1 Score | 2 * P * R / (P + R) | Balance of precision and recall |

**In this project, recall is more important than precision.** A false negative (telling a Grade 3 patient they are Grade 0) is far more dangerous than a false positive (extra checkup for a healthy patient). Always report per-class recall, especially for Grades 3 and 4.

**Confusion matrix** shows exactly which grades are confused with which — e.g., Grade 2 being classified as Grade 1 is more acceptable than Grade 4 being classified as Grade 0.

---

### What is Overfitting? How did you prevent it?

Overfitting = model memorises training data, fails to generalise to new images.

Signs: training accuracy >> validation accuracy; loss curves diverge.

Prevention in this project:
1. **Dropout** (0.5 and 0.4) — randomly disables neurons during training
2. **Data augmentation** — rotation, flip, zoom, brightness change
3. **Early stopping** — stops training when val_accuracy stops improving
4. **ReduceLROnPlateau** — reduces LR when val_loss plateaus
5. **BatchNormalization** — stabilises activations, acts as regulariser
6. **Transfer learning** — pretrained features generalise better than random init

---

### Why did you choose 384×384 as input size?

The actual training code uses 384×384. This is larger than the common 224×224 ImageNet baseline, and the reason is simple: retinal lesions can be tiny, so extra resolution helps preserve microaneurysms, hemorrhages, and vessel details.

Benefits of 384×384:
- More lesion detail than 224×224
- Better spatial signal for Grad-CAM and fine-grained classification
- Better fit for EfficientNetB4, which is designed for higher-resolution inputs

Tradeoff:
- More memory usage
- Slower training
- Smaller batch size is usually required

---

## Expected Viva Questions & Model Answers

**Q: Why does your model predict Grade 0 all the time initially?**
A: Because Grade 0 comprises 49% of training data. Standard cross-entropy minimises total loss — predicting Grade 0 for everything achieves ~49% accuracy with zero learning effort. We fix this with oversampling (balancing class counts), scaled class weights (penalising Grade 0 mistakes less), and focal loss (reducing loss for easy correct predictions).

**Q: Explain Grad-CAM in one sentence.**
A: Grad-CAM computes the gradient of a class score with respect to the last convolutional layer's feature maps, globally pools those gradients to get channel importance weights, then produces a weighted sum of feature maps showing which spatial regions most influenced the prediction.

**Q: Why freeze the base in Phase 1?**
A: The head initialises with random weights. If we allow gradients to flow through the entire network with a high LR, the large random gradients from the head will destroy the carefully pretrained base weights. Freezing the base lets the head stabilise first, then fine-tuning with a very low LR (1e-5) safely adapts the base.

**Q: What is the difference between class weights and oversampling?**
A: Class weights rescale the loss function so mistakes on minority classes cost more. Oversampling physically duplicates minority images so the model sees them equally often. Class weights operate at the loss level; oversampling operates at the data level. Using both is more effective than either alone.

**Q: Why do you use CLAHE before training?**
A: CLAHE improves local contrast on the luminance channel, which makes subtle retinal lesions more visible while avoiding the noise amplification that global histogram equalisation can cause.

**Q: Why do you use BatchNormalization in the head?**
A: It stabilises the distribution of activations during training, speeds up convergence, and adds mild regularisation.

**Q: Why do you use GlobalAveragePooling instead of Flatten?**
A: GAP drastically reduces parameter count and overfitting risk. Flatten would create a much larger dense head and make the model heavier and easier to overfit.

**Q: Why use softmax for the final layer?**
A: Because this is a 5-class single-label classification problem. Softmax gives a probability distribution across the five grades.

**Q: Why is recall more important than accuracy here?**
A: Missing a severe disease case is clinically worse than over-calling a mild one. High accuracy can still hide dangerous false negatives if the model keeps predicting the majority class.

**Q: Why are confusion matrix and per-class recall important?**
A: They show exactly which grades are being confused. A model that predicts grade 4 as grade 0 is unsafe even if overall accuracy looks acceptable.

**Q: What is the role of early stopping and ReduceLROnPlateau?**
A: Early stopping prevents over-training once validation performance stops improving. ReduceLROnPlateau lowers the learning rate when validation loss plateaus, which can help the model fine-tune more carefully.

**Q: What is MixUp and why use it?**
A: MixUp blends two images and their labels. It encourages smoother decision boundaries and improves generalisation.

**Q: What is CutMix and why use it?**
A: CutMix replaces a patch of one image with a patch from another image and mixes the labels proportionally. It forces the model to learn local features instead of overfitting to one image layout.

**Q: Why add synthetic CycleGAN or StyleGAN data?**
A: Minority grades have very few real samples. Synthetic images can help the classifier see more variability for rare classes, but they are optional because synthetic quality can vary.

**Q: Why save pickle caches?**
A: The pipeline is expensive, so caching avoids recomputing EDA, split, class weights, training history, and predictions. It also makes reruns faster and reproducible.

**Q: What happens if the model still collapses to grade 0?**
A: Check the class weights, oversampling, focal loss, training epochs, learning rate, and per-class prediction counts. In practice, you may need more epochs, lower fine-tuning LR, or stronger augmentation.

**Q: Why is CLAHE better than standard histogram equalisation?**
A: Standard equalisation amplifies noise in bright regions because it uses a single global histogram. CLAHE applies equalisation locally (tile by tile) with a clip limit that prevents over-amplification. For retinal images with highly variable local brightness (dark periphery, bright optic disc), local equalisation reveals subtle lesions more effectively.

**Q: What would you improve with more time?**
A: (1) Test-time augmentation (TTA) with more variants, including brightness and crop changes. (2) A stronger ensemble with multiple EfficientNet variants. (3) Quadratic weighted kappa as the main metric because it matches ordinal severity better than plain accuracy. (4) 5-fold cross-validation instead of a single split. (5) Better synthetic-quality filtering before adding generated samples. (6) Experiment with higher input resolution if GPU memory allows.

---

## Viva Master Sheet

Use this as the shortest possible complete revision list for the project.

### What the project does

- Input: retinal fundus image
- Output: one of 5 diabetic retinopathy grades
- Goal: detect severity early and explain the prediction with Grad-CAM

### What each script does

- `src/setup_project.py`: creates folders and checks that `train.csv` and `train_images/` exist
- `src/01_eda.py`: studies class imbalance, plots samples, computes class weights
- `src/02_preprocess.py`: resizes images, applies CLAHE, creates stratified split, oversamples training data
- `src/02b_cyclegan_generate.py`: optional CycleGAN-based synthetic augmentation
- `src/02c_stylegan_generate.py`: optional external StyleGAN generation orchestration
- `src/03_train.py`: trains EfficientNetB4 in two phases and saves the model plus history
- `src/04_evaluate.py`: evaluates predictions, saves confusion matrix, metrics, and Grad-CAM
- `app/streamlit_app.py`: demo UI for uploading an image and viewing prediction plus explanation

### Why the pipeline is designed this way

- It keeps every stage reproducible.
- It lets you rerun only one step when needed.
- It caches expensive intermediate outputs.
- It separates data prep, training, evaluation, and demo inference.

### Why the model is not trained from scratch

- The dataset is too small for training a deep CNN from random weights.
- ImageNet pretraining gives useful low-level and mid-level features.
- Transfer learning reduces overfitting and speeds up convergence.

### Why preprocessing matters

- Retinal lesions are subtle.
- CLAHE increases local contrast.
- Resizing standardises the input shape.
- The same preprocessing is used in training and demo inference.

### Why imbalance handling is critical

- Grade 0 dominates the data.
- Without correction, the model can achieve misleading accuracy by predicting only the majority class.
- The project uses oversampling, class weights, focal loss, and an ordinal penalty together.

### Why the head has GAP, BatchNorm, Dense, Dropout

- GAP reduces parameters and overfitting.
- BatchNorm stabilises activations.
- Dense layers learn task-specific separation.
- Dropout reduces memorisation.

### Why two training phases are used

- Phase 1 trains only the new head.
- Phase 2 fine-tunes the top backbone layers.
- The fine-tuning learning rate is very low to avoid destroying pretrained weights.

### Why Grad-CAM is important

- It shows where the model looked.
- It is essential for healthcare explainability.
- It helps verify that the model focuses on lesions rather than artefacts.

### Why accuracy alone is not enough

- The classes are imbalanced.
- Accuracy can hide majority-class collapse.
- You must check confusion matrix, per-class recall, macro F1, and Grad-CAM.

### Questions you should definitely be able to answer

- What is diabetic retinopathy and why is grading important?
- Why use transfer learning here?
- Why use EfficientNetB4 instead of training from scratch?
- Why is the input size 384×384?
- What does CLAHE do and why is it used?
- What is class imbalance and how is it handled here?
- What is oversampling and how is it different from class weights?
- What is focal loss and why is it useful?
- Why does the loss include an ordinal penalty?
- Why are there two training phases?
- Why is the fine-tuning learning rate very small?
- What do EarlyStopping and ReduceLROnPlateau do?
- Why are Dropout and BatchNormalization used?
- What is MixUp and what is CutMix?
- Why use synthetic CycleGAN or StyleGAN data only optionally?
- What is Grad-CAM and how is it computed?
- Why is recall more important than accuracy in this project?
- Why can validation accuracy around 0.49 be misleading?
- What do the confusion matrix and per-class metrics tell you?
- How does the Streamlit app use the trained model?

### Strong viva answer patterns

- If asked "why": answer with the problem it solves.
- If asked "how": explain the exact code step.
- If asked "what if omitted": explain the failure mode.
- If asked "how to improve": mention cross-validation, stronger augmentation, better synthetic filtering, and ensembling.

---

*This README was generated alongside the project code.*
