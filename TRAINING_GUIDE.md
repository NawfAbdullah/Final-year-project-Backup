# Training Dance-to-Music Model with Real Data

This guide walks you through the complete process of training the dance-to-music model with your real paired dance-music dataset.

## Overview

The training workflow consists of 3 main steps:

```
1. Download Dataset
   ↓
2. Prepare Data (Extract Features)
   ↓
3. Train Model
```

## Step 1: Download Dataset from Google Drive

First, download your dataset from the provided Google Drive link:

```bash
python download_dataset.py
```

This script will:
- Use `gdown` to download the entire folder from Google Drive
- Save files to `data/raw/`
- Display the downloaded files and structure

**Expected structure:**
```
data/raw/
├── video1.mp4
├── music1.wav (or .mid)
├── video2.mp4
├── music2.wav
└── ... (more dance-music pairs)
```

### Manual Download (Alternative)

If the script doesn't work, you can manually download:
1. Visit: https://drive.google.com/drive/folders/10YaioP6UV5EKvDRIDzrnCBwriXiWp5pK
2. Download the entire folder
3. Extract to `data/raw/`

## Step 2: Prepare Data

Extract dance features and music tokens from raw videos and music files:

```bash
python prepare_data.py
```

This script will:
- Scan `data/raw/` for paired video and music files
- Extract pose sequences from videos using MediaPipe
- Compute motion features (positions, velocities, accelerations, energy)
- Extract or estimate music tokens from audio/MIDI files
- Create train/val/test splits (70/20/10 by default)
- Save processed features as NPZ files in `data/prepared/`

**Output structure:**
```
data/prepared/
├── train/
│   ├── train_0000.npz
│   ├── train_0001.npz
│   └── ...
├── val/
│   └── ...
├── test/
│   └── ...
├── train_files.txt
├── val_files.txt
├── test_files.txt
└── metadata.json
```

### Customizing Data Preparation

```bash
# Custom train/val/test split
python prepare_data.py --train-ratio 0.8 --val-ratio 0.1

# Different input/output directories
python prepare_data.py --raw-dir data/custom_raw --output-dir data/custom_prepared
```

## Step 3: Train Model

Start training the model on prepared data:

```bash
python train.py
```

This will:
- Load configuration from `configs/default.yaml`
- Create train/val data loaders
- Initialize the model (3.7M parameters)
- Implement training loop with:
  - Cross-entropy loss on music token prediction
  - Learning rate warmup and cosine annealing
  - Gradient clipping (max norm = 1.0)
  - Best model checkpoint saving
  - Validation after each epoch
  - Detailed logging to `logs/` directory

### Training Configuration

Edit `configs/default.yaml` to customize training:

```yaml
# Model architecture
dance_feature_dim: 199      # Pose + motion features
condition_dim: 128          # Encoder output dimension
vocab_size: 256             # Music token vocabulary
num_layers: 4               # Transformer layers
num_heads: 8                # Attention heads
hidden_dim: 512             # Feed-forward dimension

# Training
batch_size: 8
learning_rate: 0.001
num_epochs: 50
weight_decay: 0.0001        # L2 regularization
warmup_steps: 1000          # Linear warmup

# Data
max_dance_length: 512       # Max dance frames
max_music_length: 1024      # Max music tokens
```

### Command-Line Overrides

Override config values from command line:

```bash
# Different batch size and learning rate
python train.py --batch-size 16 --learning-rate 0.0005

# Train for fewer epochs
python train.py --epochs 20

# Use different datasets
python train.py --data-dir data/custom_prepared

# Save checkpoints to different location
python train.py --output-dir my_checkpoints

# Use specific device
python train.py --device cuda  # or 'cpu'
```

### Resume from Checkpoint

Continue training from a saved checkpoint:

```bash
python train.py --checkpoint checkpoints/epoch_010.pt
```

## Training Progress

During training, you'll see:

```
────────────────────────────────────────────────────────────────
Epoch 5/50
────────────────────────────────────────────────────────────────
Training: 100%|████████████| 10/10 [00:23<00:00,  2.31s/batch]
Train loss: 4.2134
Validating: 100%|████████████| 3/3 [00:05<00:00,  1.68s/batch]
Val loss:   4.1256
✓ New best model saved (val_loss: 4.1256)
```

**Key metrics:**
- **Train loss**: Decreases as model learns
- **Val loss**: Should decrease, watch for overfitting
- **Best model**: Automatically saved when validation improves

## Outputs

### Checkpoints
Saved in `checkpoints/`:
- `best_model.pt`: Best model during training
- `epoch_005.pt`, `epoch_010.pt`, etc.: Periodic snapshots

### Logs
Detailed training logs in `logs/training_YYYYMMDD_HHMMSS.log`

Includes:
- Configuration used
- Dataset sizes
- Model parameters
- Loss values per epoch
- Checkpoint save information

## Troubleshooting

### "Data directory not found"
```bash
# Make sure to run data preparation first
python prepare_data.py
```

### "No paired dance-music files found"
Check that raw data is in correct format:
```
data/raw/
├── video.mp4 + music.wav
├── video.mp4 + music.mid
```

### Out of Memory (OOM)
Reduce batch size:
```bash
python train.py --batch-size 4
```

### Training is very slow
- Reduce data preparation overhead: pre-extract all features (already done)
- Use GPU if available: installed CUDA support automatically used
- Use fewer workers in DataLoader (set num_workers=0 in train.py)

### Poor quality results
This is expected initially:
- Train for more epochs (increase `num_epochs` in config)
- Use more training data (more video-music pairs)
- Fine-tune learning rate (try 0.0005 or 0.002)

## Next Steps

After training completes:

1. **Evaluate model:**
   ```bash
   python generate.py path/to/test_video.mp4 --model checkpoints/best_model.pt
   ```

2. **Listen to generated music:**
   ```bash
   python listen.py output_music.mid
   ```

3. **Analyze training results:**
   - Check loss curves in logs
   - Compare with untrained model
   - Evaluate on test set

## Expected Training Time

| Hardware | Dataset Size | Time/Epoch | Total (50 epochs) |
|----------|--------------|-----------|------------------|
| CPU      | 10 samples   | ~10 min   | ~8 hours         |
| CPU      | 100 samples  | ~100 min  | ~80 hours        |
| GPU      | 10 samples   | ~1 min    | ~50 min          |
| GPU      | 100 samples  | ~10 min   | ~8 hours         |

Times are approximate and depend on video/music lengths.

## Understanding the Training Process

### 1. Dance Feature Extraction
- MediaPipe detects 33 body keypoints per frame
- Computes: positions, velocities, accelerations, energy
- Output: (T, 199) feature matrix per video

### 2. Model Architecture
- **Dance Encoder**: Transforms dance features → condition vector
- **Music Transformer**: Generates music tokens conditioned on dance
- **Loss**: Cross-entropy on token prediction

### 3. Optimization
- **Optimizer**: AdamW (adaptive learning rate)
- **Learning Rate Schedule**:
  - Warmup: Linear increase for 1000 steps
  - Annealing: Cosine decay to 0
- **Gradient Clipping**: Max norm = 1.0 (prevents explosion)

### 4. Validation Strategy
- Compute loss on validation set after each epoch
- Save model when validation loss improves
- No early stopping (trains full 50 epochs by default)

## Tips for Best Results

1. **Dataset Quality**
   - Ensure dance videos match music tempo
   - Use synchronized dance-music pairs
   - More diverse movements → better generalization

2. **Training Configuration**
   - Start with default config (tested baseline)
   - Increase batch size if GPU memory allows
   - Train for at least 20 epochs

3. **Monitoring**
   - Check logs for loss convergence
   - Periodic validation shows overfitting
   - Save checkpoints at different epochs

4. **Data Augmentation** (Optional)
   - Can add video brightness/contrast variation
   - Can add slight tempo changes to music
   - Improves robustness (implement in prepare_data.py)

## Command Reference

```bash
# Complete workflow
python download_dataset.py           # Step 1: Download
python prepare_data.py              # Step 2: Prepare features
python train.py                     # Step 3: Train model

# With options
python train.py \
  --data-dir data/prepared \
  --batch-size 8 \
  --epochs 50 \
  --learning-rate 0.001

# Resume training
python train.py --checkpoint checkpoints/epoch_020.pt

# Generate music with trained model
python generate.py video.mp4 --model checkpoints/best_model.pt --listen
```

## Questions?

For specific issues:
- Check `logs/training_*.log` for detailed error messages
- Verify data format with: `python -c "import numpy as np; d=np.load('data/prepared/train/train_0000.npz'); print(d.files)"`
- Test inference with a small trained model: `python generate.py sample_video.mp4`
