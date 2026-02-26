# Disk Space Management Guide

## Problem
The Google Drive folder has 50+ files, but `gdown` can only download folders with ≤50 files. Additionally, video files are large, so training with limited disk space requires smart management.

## Solution: Incremental Training with Cleanup

### File Size Reference
- Raw video files (MP4): ~100-300 MB each
- Prepared data files (NPZ): ~5-20 MB each (much smaller!)
- Total dataset: ~50 videos = ~5-15 GB raw, ~250-1000 MB prepared

### Recommended Workflow

#### Option 1: Automated (Recommended)
```bash
python train_incremental.py
```

This script:
1. Downloads dataset from Google Drive
2. Prepares data (extracts features to `.npz` files)
3. **Automatically deletes raw video files** after preparation (saves ~5-15 GB!)
4. Trains the model on the smaller `.npz` files
5. Monitors disk space throughout

#### Option 2: Manual Control
```bash
# Step 1: Download files one-by-one (bypasses 50-file limit)
python download_individual_files.py

# Step 2: Prepare data (converts videos to feature files)
python prepare_data.py

# Step 3: Delete raw videos to free up space
# (Files are in: data/raw/*.mp4, data/raw/*.avi)
# Prepared data is in: data/prepared/*.npz (KEEP THESE!)

# Step 4: Train the model
python train.py --batch-size 4 --epochs 30 --learning-rate 0.0005
```

### Key Files to Keep/Delete

**KEEP (required for training):**
```
data/prepared/
├── *.npz              # Feature files (dance + music tokens)
├── train_pairs.json   # Training data metadata
├── val_pairs.json
└── test_pairs.json
```

**DELETE (safe to remove after data preparation):**
```
data/raw/
├── *.mp4    # Video files (100-300 MB each)
├── *.avi    # Other video formats
├── *.wav    # Audio files
└── *.mid    # MIDI files (if extracted already)
```

**Savings:** Deleting raw files frees up **5-15 GB** of disk space!

---

## Disk Space Monitoring

Check available space before starting:
```powershell
# Windows PowerShell
Get-Volume | Select-Object DriveLetter,Size,SizeRemaining
```

Expected disk usage during different phases:
- **Download phase:** Need ~5 GB free (raw videos)
- **Preparation phase:** Need ~1 GB free (raw + prepared together)
- **Training phase:** Only need ~1 GB (prepared data only)

---

## Step-by-Step Guide

### 1️⃣ Download Files
```bash
# Automatically downloads 48 files from Google Drive
python download_individual_files.py
```

**Output:** Files saved to `data/raw/`

**If downloads fail:**
- Check internet connection
- Manually download from: https://drive.google.com/drive/folders/10YaioP6UV5EKvDRIDzrnCBwriXiWp5pK
- Extract files to: `C:\Users\knawf\finalyear\data\raw\`

### 2️⃣ Prepare Data
```bash
python prepare_data.py
```

**What it does:**
- Scans `data/raw/` for paired videos + music
- Extracts dance features from videos (33 keypoints × 199D features)
- Converts music to token sequences (256 token vocabulary)
- Creates `data/prepared/` with compact `.npz` files

**Output:**
- `data/prepared/train_*.npz` (training examples)
- `data/prepared/val_*.npz` (validation examples)
- `data/prepared/test_*.npz` (test examples)
- `data/prepared/metadata.json` (dataset info)

**This step takes:** ~10-60 minutes (depending on video count)

### 3️⃣ Clean Up Raw Files (Optional but Recommended)
```powershell
# Windows PowerShell - safely delete raw videos
Remove-Item data/raw/*.mp4 -Force
Remove-Item data/raw/*.avi -Force
Remove-Item data/raw/*.wav -Force
```

**OR** use Python:
```python
import shutil
shutil.rmtree('data/raw')  # Removes entire raw folder
```

**Freed space:** ~5-15 GB depending on video count

### 4️⃣ Train Model
```bash
python train.py --batch-size 4 --epochs 30 --learning-rate 0.0005
```

**This step takes:**
- CPU: ~8-80 hours (varies based on data size)
- GPU: ~1-8 hours (if CUDA available)

**Output:**
- `checkpoints/best_model.pt` (best model from training)
- `checkpoints/epoch_XXX.pt` (periodic snapshots)
- `logs/training_*.log` (detailed training metrics)

---

## Advanced: Batch Training (If Very Limited Space)

If even 5 GB isn't available, download and train in smaller batches:

```bash
# Batch 1: Download first 12 files
python download_individual_files.py  # (specify first 12)
python prepare_data.py
python train.py --epochs 10           # Train on batch 1
Remove-Item data/raw/*.mp4 -Force     # Clean up

# Batch 2: Download next 12 files
python download_individual_files.py  # (specify next 12)
python prepare_data.py
python train.py --epochs 10 --resume  # Resume training
Remove-Item data/raw/*.mp4 -Force     # Clean up

# ... repeat for remaining batches
```

Each batch only needs ~2 GB of space.

---

## Troubleshooting

### "Not enough space to prepare data"
✗ **Problem:** Raw videos + prepared files exceed disk space

✓ **Solution:**
1. Check available space: `python train_incremental.py` shows this
2. Delete other large files temporarily
3. Process smaller batch of videos

### "Download failed for some files"
✗ **Problem:** Google Drive timeout or network issue

✓ **Solution:**
1. Manually download from: https://drive.google.com/drive/folders/10YaioP6UV5EKvDRIDzrnCBwriXiWp5pK
2. Extract to: `data/raw/`
3. Re-run: `python prepare_data.py`

### "Model training very slow"
✗ **Problem:** Using CPU instead of GPU

✓ **Solution:**
1. Check if CUDA available: `python -c "import torch; print(torch.cuda.is_available())"`
2. If True, PyTorch will auto-use GPU (10× faster)
3. If False, training will use CPU (still works, just slower)

### "Out of memory error during training"
✗ **Problem:** Batch size too large for available RAM

✓ **Solution:**
```bash
# Reduce batch size
python train.py --batch-size 2 --epochs 30
```

---

## Summary

| Task | Time | Space | Command |
|------|------|-------|---------|
| Download | 10-30 min | ↑ 5-15 GB | `python download_individual_files.py` |
| Prepare data | 10-60 min | ↑ 1 GB (temp) | `python prepare_data.py` |
| Delete raw files | 1 min | ↓ 5-15 GB | `Remove-Item data/raw/*.mp4` |
| Train model | 8-80 hours | Stable 1 GB | `python train.py --batch-size 4` |

**Recommended:** Use `python train_incremental.py` to automate all steps including cleanup!

---

## Next Steps

1. **Run:** `python train_incremental.py` or `python download_individual_files.py`
2. **Monitor:** Watch `logs/training_*.log` for progress
3. **Evaluate:** Generate music with trained model
4. **Fine-tune:** Adjust hyperparameters if needed

Happy training! 🎵📊
