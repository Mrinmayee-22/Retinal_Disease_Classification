# Retinal Disease Classification Project Explanation

This document explains the full retinal_v2 project in a code-oriented way. It focuses on what the project does, how the pipeline is structured, which models and techniques are used, and why those choices were made.

## 1. Project Goal

The project predicts diabetic retinopathy severity from retinal fundus images.

The output is one of 5 classes:

- Grade 0: No DR
- Grade 1: Mild
- Grade 2: Moderate
- Grade 3: Severe
- Grade 4: Proliferative DR

This is a multi-class image classification problem, but it is also an imbalanced and ordinal medical problem. That means the class frequencies are uneven, and the grades have a natural order of severity.

## 2. Why This Problem Needs Special Handling

Retinal images are difficult for three main reasons:

- The dataset is small compared with typical deep-learning datasets.
- The classes are highly imbalanced, with Grade 0 dominating.
- The lesions are subtle and visually small, so preprocessing matters.

Because of that, a plain CNN trained from scratch is not ideal. The code uses transfer learning, contrast enhancement, imbalance handling, and explainability tools to make the system more useful and more defensible.

## 3. Project Structure

The pipeline is split into scripts so each stage can be rerun independently and cached.

- `run.py`: orchestrates the full pipeline
- `config.py`: stores all paths, labels, hyperparameters, and switches
- `src/setup_project.py`: creates the folder structure and validates the dataset
- `src/01_eda.py`: explores class imbalance, sample images, and class weights
- `src/02_preprocess.py`: applies CLAHE, splits the data, and oversamples training data
- `src/02b_cyclegan_generate.py`: optional CycleGAN synthetic augmentation
- `src/02c_stylegan_generate.py`: optional external StyleGAN orchestration
- `src/03_train.py`: trains the classification model
- `src/04_evaluate.py`: evaluates results and creates Grad-CAM
- `app/streamlit_app.py`: demo interface for inference and explanation

## 4. Data Flow

The data starts in `data/raw/`.

- `train.csv` contains image IDs and diagnosis labels.
- `train_images/` contains retinal PNG images.

After preprocessing, the images are copied into `data/processed/` by split and grade.

This makes the later training code simpler because it can load the already processed images directly from disk.

## 5. Why `config.py` Exists

`config.py` centralises all important settings.

It defines:

- folder paths
- image size
- batch size
- number of classes
- learning rates
- number of epochs
- unfreeze depth for fine-tuning
- class labels and descriptions
- augmentation toggles
- synthetic data options

Why this is useful:

- You do not hardcode paths in multiple scripts.
- You can change training settings in one place.
- The project becomes easier to explain and maintain.

## 6. Step 0: Setup and Validation

The setup script creates the required project folders and checks whether the Kaggle dataset is present.

Why this step matters:

- later scripts assume the folder tree already exists
- it prevents errors caused by missing directories
- it confirms the raw dataset was downloaded correctly

## 7. Step 1: EDA and Class Weights

The EDA script studies the dataset before training.

It does four main things:

1. Loads the CSV and attaches image paths.
2. Checks which files exist.
3. Plots class imbalance, sample images, and image properties.
4. Computes class weights.

### Why EDA matters

This is where you discover the biggest issue in the dataset: class imbalance.

If the model learns to predict Grade 0 too often, it can get deceptively high accuracy while failing clinically. EDA makes that visible before training starts.

### Why class weights are used

Class weights make mistakes on minority classes more expensive during training.

That means the model is pushed to pay more attention to rare grades such as Grade 3 and Grade 4.

## 8. Step 2: Preprocessing

The preprocessing script does the actual image preparation.

### What it does

- reads raw retinal images
- resizes them to the configured input size
- converts BGR to RGB
- applies CLAHE on the LAB luminance channel
- creates stratified train/validation/test splits
- oversamples the training set so all classes appear equally often
- saves the resulting split to a pickle file

### Why CLAHE is used

CLAHE stands for Contrast Limited Adaptive Histogram Equalization.

It improves local contrast without amplifying noise too much. That is useful for retinal images because lesions like microaneurysms, hemorrhages, and exudates can be hard to see in raw images.

### Why oversampling is used

Oversampling repeats minority-class examples in the training set so the model sees a more balanced distribution.

This helps prevent majority-class collapse, where the model keeps predicting Grade 0 because that is the easiest way to reduce loss.

### Why the split is stratified

Stratified splitting preserves the class distribution in train, validation, and test sets.

This is important because with imbalanced data, a random split could accidentally remove too many rare samples from validation or test.

## 9. Optional Synthetic Augmentation

The project includes two optional synthetic-data paths.

### CycleGAN path

The CycleGAN script can train a small image-to-image translation model and generate synthetic images into grade folders.

Why this exists:

- minority classes have too few real examples
- additional synthetic images can increase variety
- the training set can become less biased toward the majority grade

### StyleGAN path

The StyleGAN script is an orchestrator, not a full generator.

It calls an external command if one is configured in `config.py`.

Why this exists:

- it lets you plug in any external generator
- it keeps the main project code simple
- generated images are stored in the expected folder structure

### Important note

Synthetic images can help, but they are not automatically better than real images. They should be treated as optional augmentation, not as guaranteed ground truth.

## 10. Step 3: Model Training

The training script is the core of the project.

### Model used

The code uses EfficientNetB4 pretrained on ImageNet.

This is the actual model used in code, not EfficientNetB3.

## 10. Step 3: Model Training

The training script is the core of the project.

### Model used

The code uses EfficientNetB4 pretrained on ImageNet.

This is the actual model used in code, not EfficientNetB3.

### Architecture Diagram

```
Input Image (384×384×3, RGB)
     |
     v
[EfficientNetB4 Backbone — pretrained on ImageNet]
     |
     | (Transfer Learning — Phases 1 & 2)
     |
     v
[GlobalAveragePooling2D]
     |
     v
[Dense(768, activation='relu') → BatchNorm → Dropout(0.5)]
     |
     v
[Dense(384, activation='relu') → BatchNorm → Dropout(0.4)]
     |
     v
[Dense(5, activation='softmax')]  ← output: 5 grades (0–4)
     |
     v
Grade Prediction + Confidence Scores
     |
     +--→ Grad-CAM Heatmap Generation
     |    (last conv layer gradients)
     |
     v
Output: Grade + Confidence + Explanation
```

### Why EfficientNetB4 is used

EfficientNetB4 is a strong transfer-learning backbone because:

- it is more parameter-efficient than many older CNNs
- it uses compound scaling for width, depth, and resolution
- it works well when fine spatial detail matters
- it is suitable for higher-resolution inputs like 384×384

For retinal disease grading, this is useful because tiny lesions and subtle vessel changes matter.

### Why transfer learning is used

The dataset is too small to train a large CNN from scratch.

ImageNet pretraining gives the backbone generic visual features such as edges, textures, and shapes. The project then adapts those features to retinal pathology.

### Why there are two phases

#### Phase 1: head training

- backbone is frozen
- only the classification head is trained
- learning rate is higher than phase 2

Why:

- the new head starts from random weights
- freezing the backbone protects pretrained features
- the head can learn the label mapping first

#### Phase 2: fine-tuning

- top layers of the backbone are unfrozen
- only a portion of the pretrained network is updated
- learning rate is very small

Why:

- the model can adapt high-level features to retinal images
- a small learning rate avoids destroying pretrained weights
- this often improves validation performance when done carefully

### Why the classifier head is built this way

The head uses:

- GlobalAveragePooling2D
- BatchNormalization
- Dense layers
- Dropout
- Softmax output

#### GlobalAveragePooling2D

Reduces the spatial feature maps into a compact vector.

Why:

- fewer parameters than Flatten
- less overfitting
- simpler and more robust

#### BatchNormalization

Stabilises activations and helps training converge faster.

#### Dense layers

Learn task-specific separation between the 5 grades.

#### Dropout

Randomly disables some neurons during training.

Why:

- reduces overfitting
- forces the network to learn more robust features

#### Softmax output

Produces a probability distribution across the 5 classes.

### Loss function used

The code uses ordinal focal loss.

This combines:

- focal loss
- class weighting
- ordinal distance penalty

#### Why focal loss is used

Standard cross-entropy gives too much importance to easy examples. Focal loss reduces the contribution of easy predictions and focuses training on hard examples.

This is useful when the model becomes too confident on the majority class.

#### Why ordinal penalty is used

The classes are ordered by severity.

Predicting Grade 4 as Grade 3 is less wrong than predicting Grade 4 as Grade 0. The ordinal term encourages the model to respect that distance.

### Augmentation used during training

The training generator includes:

- rotation
- width shift
- height shift
- horizontal flip
- zoom
- brightness variation
- shear

Why:

- retinal images vary naturally in orientation and brightness
- augmentation improves generalisation
- it reduces the chance of memorising the training set

### MixUp and CutMix

These are optional batch-level augmentations.

#### MixUp

Mixes two images and their labels with a weighted average.

Why:

- encourages smoother decision boundaries
- improves robustness
- reduces overconfidence

#### CutMix

Cuts a patch from one image and replaces it with a patch from another.

Why:

- forces the model to learn local features
- improves generalisation
- works well with image classification tasks

### Callbacks used

The training script uses:

- ModelCheckpoint
- EarlyStopping
- ReduceLROnPlateau
- CSVLogger

Why these are useful:

- ModelCheckpoint saves the best validation model
- EarlyStopping stops training when validation stops improving
- ReduceLROnPlateau lowers learning rate if training stalls
- CSVLogger stores the epoch-by-epoch training log

## 11. Step 4: Evaluation

The evaluation script does not retrain the model.

It loads the saved trained model and computes:

- accuracy
- precision
- recall
- F1 score
- confusion matrix
- Grad-CAM images

### Why accuracy alone is not enough

In imbalanced medical classification, a model can get misleading accuracy by predicting the majority class too often.

That is why per-class recall and confusion matrix are more important.

### Why recall matters more clinically

Missing a severe DR case is more dangerous than giving an extra checkup to a healthy case.

So recall, especially for Grades 3 and 4, is very important.

### Why Grad-CAM is used

Grad-CAM shows which image regions influenced the prediction.

This matters in healthcare because the model should focus on medically meaningful areas such as lesions, hemorrhages, and abnormal vessels rather than borders or background artefacts.

## 12. Tech Stack & Workflow

### Full Inference Pipeline

```
Retinal Image (PNG/JPG)
     |
     v
[app/streamlit_app.py]
     |
     +--→ Preprocess (resize + CLAHE)
     |
     v
[models/trained_model/best_model.keras]
     |
     v
[Predict: forward pass → softmax]
     |
     v
Grade Prediction + 5 Confidence Scores
     |
     v
[Grad-CAM Computation]
     |
     +--→ Last Conv Layer Gradients
     +--→ Global Average Pooling of Gradients
     +--→ Weighted Feature Map Sum
     +--→ ReLU + Normalize
     |
     v
Heatmap + Overlay
     |
     v
Display in Streamlit UI
```

### Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Deep Learning** | TensorFlow/Keras 2.16+ | Model training, inference |
| **Computer Vision** | OpenCV + PIL | Image preprocessing, CLAHE, resizing |
| **Data Processing** | NumPy, Pandas | Array ops, CSV handling |
| **Metrics** | scikit-learn | Accuracy, precision, recall, class weights |
| **UI/Frontend** | Streamlit 1.36+ | Interactive demo for inference |
| **Visualization** | Matplotlib, Seaborn | Training plots, confusion matrix, Grad-CAM |
| **Utilities** | tqdm, Kaggle CLI | Progress bars, dataset download |

### Dependencies Summary

- **tensorflow==2.16.2** — DL framework, model training/inference
- **opencv-python==4.10.0.84** — CLAHE, image I/O, transformations
- **numpy==1.26.4** — Fast array operations
- **pandas==2.2.2** — DataFrames for train/val/test splits
- **scikit-learn==1.5.1** — Class weight computation, metrics
- **stream lit==1.36.0** — Web UI for interactive inference
- **matplotlib==3.8.4, seaborn==0.13.2** — Plotting and heatmaps

Install all at once:
```bash
pip install -r requirements.txt
```

### Utilities Module

Located in `utils/`, there may be helper functions for:
- Metrics computation (custom recall, ordinal F1 if added)
- Data loading and caching
- Plot generation utilities
- Grad-CAM computation helper

These are imported by training and evaluation scripts to keep main scripts concise.

---

## 13. Streamlit App

The Streamlit app provides an interactive demo.

It allows the user to:

- upload a retinal image
- choose demo images from the processed test set
- see the predicted grade
- view confidence per class
- optionally display Grad-CAM

Why this is useful:

- good for presentations
- good for manual testing
- good for demonstrating explainability

## 13. Streamlit App — UI & Inference

The Streamlit app provides an interactive demo for end users and stakeholders.

### Location and Running

- **File:** `app/streamlit_app.py`
- **Command:** `streamlit run app/streamlit_app.py`
- **URL:** http://localhost:8501

### Features

1. **Image Upload**
   - Users drag-drop or select a PNG/JPG retinal image
   - File uploader is cached for performance

2. **Demo Buttons**
   - One button per grade (0–4) in a row
   - Loads reliable test samples that were correctly classified
   - Useful for quick testing without uploading

3. **Prediction Display**
   - Shows predicted grade with color-coded urgency badge
   - Displays confidence % with progress bar
   - Shows top 3 predictions in ranked cards

4. **Grad-CAM Heatmap**
   - Three tabs: Overlay, Raw Heatmap, Original
   - Overlay blends heatmap with preprocessed image
   - Explains which regions influenced the prediction

5. **Configurable Toggles**
   - **CLAHE Enhancement:** enable/disable preprocessing
   - **Show Grad-CAM Heatmap:** toggle explanation
   - **Heatmap Opacity:** adjust transparency (0.2–0.8)

6. **Sidebar Info**
   - Grade guide with urgency icons
   - Training results summary (best validation accuracies)
   - No longer shows "About" section

### How It Works

```python
@st.cache_resource
def load_model():
    # Load best_model.keras from models/trained_model/
    return tf.keras.models.load_model(path)

# On image upload:
1. Preprocess (resize + CLAHE)
2. Run TTA (predict + horizontal flip, average)
3. Get softmax output for all 5 classes
4. Compute Grad-CAM on predicted class
5. Display results
```

### Key Design Choices

- **TTA (Test-Time Augmentation):** Slightly improves prediction stability
- **Caching:** Model loads once, subsequent inferences are fast
- **Demo samples:** Loaded from processed test set with cached predictions
- **Responsive UI:** Organized in columns and tabs for clarity

### Model Loading Logic

The app tries to load the model from multiple formats in order:
1. `models/trained_model/best_model.keras` ← used
2. `models/trained_model/best_model.h5`
3. `models/trained_model/saved_model/`

If none exist, it shows an error and prompts to run training first.

---

## 14. What Actually Improves Accuracy Here

The project improves accuracy through several combined techniques:

- pretrained EfficientNetB4 backbone
- CLAHE preprocessing
- balanced training via oversampling
- class weights
- focal loss
- ordinal penalty
- augmentation
- MixUp/CutMix
- two-phase fine-tuning
- low learning rate during phase 2
- optional synthetic data

The key idea is that accuracy improves when the model is not allowed to take the easy shortcut of predicting Grade 0 for everything.

## 15. Common Viva Questions You Should Be Ready For

- What problem is this project solving?
- Why is diabetic retinopathy classification important?
- What is transfer learning?
- Why use EfficientNetB4?
- Why not train from scratch?
- Why is the input size 384×384?
- What is CLAHE and why use it?
- What is class imbalance?
- What is oversampling?
- What are class weights?
- What is focal loss?
- What is ordinal loss and why is it needed here?
- Why are there two training phases?
- Why freeze the backbone at first?
- Why use a low learning rate during fine-tuning?
- What is the use of Dropout and BatchNormalization?
- What is MixUp?
- What is CutMix?
- What is Grad-CAM?
- Why is recall more important than accuracy?
- Why is validation accuracy around 0.49 not necessarily good?
- What would you improve if you had more time?

## 16. Best Short Viva Summary

If you need a short answer, say this:

""This project classifies retinal fundus images into 5 diabetic retinopathy grades using EfficientNetB4 transfer learning. It uses CLAHE preprocessing, stratified splitting, oversampling, class weights, focal loss, ordinal penalty, augmentation, and optional synthetic data to handle imbalance and improve accuracy. The model is trained in two phases: head training and fine-tuning. Grad-CAM is used to explain the prediction, and the Streamlit app shows the result interactively."

---

## 17. Deployment & Preservation

### Model Backup

A timestamped backup of the trained model, config, and metadata is stored in `backup/`:

- Each backup folder: `model_backup_YYYYMMDD_HHMMSS/`
- Zipped version: `model_backup_YYYYMMDD_HHMMSS.zip`
- Contains: trained model, training history, config, requirements

See `MODEL_BACKUP_RESTORE_GUIDE.md` for restore commands.

### Files to Preserve

**Must keep (for Streamlit to work):**
- `models/trained_model/best_model.keras` or `.h5`
- `config.py`
- `requirements.txt`
- `app/streamlit_app.py`

**Recommended to keep (for demo + training insights):**
- `outputs/training_history.pkl`
- `outputs/test_predictions.pkl`
- `data/processed/` (test set for demo buttons)

**Safe to delete (can be regenerated):**
- `outputs/plots/`, `outputs/confusion_matrix/`, `outputs/gradcam_results/`
- `data/raw/` (if you have the Kaggle download URL)
- `src/` (if you don't plan to retrain)

---

## 18. Common Implementation Pitfalls Answered

**Q: The model only predicts Grade 0. Why?**
- Likely the focal loss weight is too low or Phase 1 trained too long.
- Solution: Increase `ORDINAL_LAMBDA`, lower `PHASE2_LR` to 1e-6, or use `--fresh` to retrain.

**Q: Validation accuracy is high but test accuracy is low. What happened?**
- Possible overfitting or dataset shift.
- Check confusion matrix to see which grades are confused.
- Try stronger augmentation: increase `MIXUP_ALPHA`, `CUTMIX_ALPHA`, or rotation angles.

**Q: Grad-CAM heatmap is blank/all red/all blue. Why?**
- The last convolutional layer may not exist or the model loaded incorrectly.
- The prediction confidence may be too uniform across classes.
- Verify the model file is the correct trained one, not a fresh random one.

**Q: Streamlit app crashes when I upload an image.**
- Check that the model file exists: `models/trained_model/best_model.keras`.
- Check the image format (PNG/JPG accepted).
- Check the error log in terminal for more details.

**Q: I want to use a different input size. What breaks?**
- Change `CFG.IMG_SIZE` in `config.py`.
- Re-tile CLAHE parameters if needed.
- Retrain the model (`python run.py --retrain`).
- The backbone weights will change, so predictions will differ.

---

## 19. File Organization Rationale

Why the project structure is optimal:

| Folder | Why |
|--------|-----|
| `src/` | Scripts for pipeline, each step is independent and cacheable |
| `app/` | UI code separate from ML pipeline, easier to maintain |
| `data/raw/` | Original Kaggle files, read-only reference |
| `data/processed/` | Preprocessed, split images, generated by pipeline |
| `models/trained_model/` | Inference-ready model, deployable artifact |
| `models/checkpoints/` | Phase 1 checkpoint for resuming  |
| `outputs/` | All results: metrics, plots, predictions, caches |
| `backup/` | Model snapshots, safe from accidental overwrites |
| `config.py` | Single source of truth for all settings |
| `run.py` | Orchestrator, easy to understand full pipeline |

**Why `.py` instead of Jupyter:**
1. Production-grade code is cleaner in `.py`
2. Terminal execution is more scalable
3. Easy ci/cd integration
4. Stack traces and debugging are cleaner
5. Caching via pickle lets you skip steps without notebook magic

---

## 20. Next Steps & Improvements

If you have more time, consider:

1. **Cross-validation:** Use 5-fold CV instead of a single train/val/test split.
2. **Ensemble:** Train multiple model backbones and vote on predictions.
3. **Quadratic Weighted Kappa:** Use as main metric (respects ordinal nature).
4. **Stronger synthetic data:** Filter generated images by confidence before adding.
5. **Higher resolution:** Try 512×512 if GPU memory allows.
6. **External validation:** Test on a different diabetic retinopathy dataset.
7. **Regression + classification:** Predict continuous severity as auxiliary task."
