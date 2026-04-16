# Model Backup And Restore Guide

This guide explains how to safely back up and restore the trained retinal model so Streamlit keeps working later without retraining.

## What To Back Up

Required files:

- `models/trained_model/best_model.keras` or `models/trained_model/best_model.h5`
- `config.py`
- `requirements.txt`

Recommended files:

- `outputs/training_history.pkl`
- `outputs/test_predictions.pkl`
- `outputs/train_val_test_split.pkl`
- `outputs/class_weights.pkl`

Optional (for full reproducibility):

- `data/processed/`
- `models/checkpoints/`

## Create A Timestamped Backup (PowerShell)

Run this from the project root folder (`retinal_v2`):

```powershell
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$backupRoot = ".\backup"
$backupDir = Join-Path $backupRoot ("model_backup_" + $ts)

New-Item -ItemType Directory -Path $backupDir -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $backupDir "models\trained_model") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $backupDir "outputs") -Force | Out-Null

Copy-Item .\models\trained_model\* (Join-Path $backupDir "models\trained_model") -Force

foreach ($f in @(
  ".\outputs\training_history.pkl",
  ".\outputs\test_predictions.pkl",
  ".\outputs\train_val_test_split.pkl",
  ".\outputs\class_weights.pkl",
  ".\config.py",
  ".\requirements.txt"
)) {
  if (Test-Path $f) {
    Copy-Item $f $backupDir -Force
  }
}

$zipPath = Join-Path $backupRoot ((Split-Path $backupDir -Leaf) + ".zip")
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
Compress-Archive -Path (Join-Path $backupDir "*") -DestinationPath $zipPath -Force

Write-Host "Backup created at: $backupDir"
Write-Host "Zip created at:    $zipPath"
```

## Restore From Backup (PowerShell)

If you have a folder backup:

```powershell
$src = ".\backup\model_backup_YYYYMMDD_HHMMSS"

Copy-Item (Join-Path $src "models\trained_model\*") .\models\trained_model\ -Force

foreach ($name in @("training_history.pkl", "test_predictions.pkl", "train_val_test_split.pkl", "class_weights.pkl")) {
  $p = Join-Path $src $name
  if (Test-Path $p) {
    Copy-Item $p .\outputs\ -Force
  }
}

if (Test-Path (Join-Path $src "config.py")) {
  Copy-Item (Join-Path $src "config.py") .\config.py -Force
}
if (Test-Path (Join-Path $src "requirements.txt")) {
  Copy-Item (Join-Path $src "requirements.txt") .\requirements.txt -Force
}
```

If you have a zip backup:

```powershell
$zip = ".\backup\model_backup_YYYYMMDD_HHMMSS.zip"
$extractTo = ".\backup\restore_temp"

if (Test-Path $extractTo) { Remove-Item $extractTo -Recurse -Force }
Expand-Archive -Path $zip -DestinationPath $extractTo -Force

# Then run the same restore copy commands using $extractTo as source.
```

## Verify After Restore

1. Confirm one model file exists in `models/trained_model/`.
2. Activate environment and reinstall dependencies if needed.
3. Start app:

```powershell
streamlit run app/streamlit_app.py
```

4. Open one sample image and verify inference runs.

## Can You Store The Model In A Memory Bank?

Short answer: not recommended.

- A memory bank is best for notes, paths, commands, and small metadata.
- Trained model files (`.keras`, `.h5`) are binary and large, so they should be stored in normal storage systems.

Better options:

- Local backup folder + zip (this guide)
- Google Drive / OneDrive / Dropbox
- External SSD/HDD
- Git LFS or DVC (if you want versioned model artifacts)
