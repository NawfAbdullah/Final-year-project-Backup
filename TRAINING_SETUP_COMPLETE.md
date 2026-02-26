# Training Setup Complete ✓

Your dance-to-music model is now ready for training with real data from your Google Drive dataset!

## What Was Created

### 1. Download Script (`download_dataset.py`)
- Automatically downloads your Google Drive folder
- Supports both manual and automated download
- Saves to `data/raw/` directory

### 2. Data Preparation Script (`prepare_data.py`)
- Extracts pose features from dance videos using MediaPipe
- Extracts/estimates music tokens from MIDI or audio files
- Creates train/val/test splits (70/20/10)
- Saves processed data as NPZ files

### 3. Enhanced Training Script (`train.py`)
- Complete training pipeline with:
  - Model initialization
  - Data loading
  - Training loop with validation
  - Checkpoint saving (best + periodic)
  - Comprehensive logging
  - Learning rate scheduling

### 4. Documentation
- `START_TRAINING.md` - Quick start guide
- `TRAINING_GUIDE.md` - Detailed training reference

## Quick Start

```bash
# Step 1: Download dataset from Google Drive
python download_dataset.py

# Step 2: Prepare features from videos/music
python prepare_data.py

# Step 3: Train the model
python train.py

# Monitor training logs
tail -f logs/training_*.log
```

## Expected Output Structure

After completing all steps:

```
project/
├── data/
│   ├── raw/                    # Downloaded from Google Drive
│   │   ├── video1.mp4
│   │   ├── music1.wav
│   │   └── ... (your data)
│   └── prepared/               # After prepare_data.py
│       ├── train/              # 70% of samples
│       │   └── train_*.npz
│       ├── val/                # 20% of samples
│       │   └── val_*.npz
│       ├── test/               # 10% of samples
│       │   └── test_*.npz
│       ├── train_files.txt
│       ├── val_files.txt
│       └── metadata.json
├── checkpoints/                # After train.py
│   ├── best_model.pt           # Best validation loss
│   ├── epoch_005.pt
│   ├── epoch_010.pt
│   └── ...
└── logs/                        # Training logs
    └── training_*.log
```

## Configuration

Default training settings in `configs/default.yaml`:

```yaml
# Model
dance_feature_dim: 199
condition_dim: 128
vocab_size: 256
num_layers: 4
num_heads: 8
hidden_dim: 512

# Training
batch_size: 8                    # Adjust for your hardware
learning_rate: 0.001
num_epochs: 50
weight_decay: 0.0001
warmup_steps: 1000

# Data
max_dance_length: 512
max_music_length: 1024
```

## Customization

Override defaults from command line:

```bash
# Smaller batch size (less memory)
python train.py --batch-size 4

# Faster convergence
python train.py --learning-rate 0.0005 --epochs 30

# Use GPU explicitly
python train.py --device cuda

# Custom data directory
python train.py --data-dir data/my_custom_data

# Resume from checkpoint
python train.py --checkpoint checkpoints/epoch_020.pt
```

## Features Included

✓ **Automatic download** from Google Drive
✓ **Feature extraction** (MediaPipe pose → motion features)
✓ **Data splitting** (train/val/test)
✓ **Comprehensive logging** (logs/ directory)
✓ **Checkpoint management** (best model + periodic saves)
✓ **Learning rate scheduling** (warmup + cosine annealing)
✓ **Gradient clipping** (stability)
✓ **Validation monitoring** (detect overfitting)
✓ **Cross-entropy loss** (music token prediction)
✓ **Error handling** (informative messages)

## What Gets Extracted

### Dance Features (per video frame)
- 33 body keypoints (x, y, z coordinates) from MediaPipe
- Motion vectors: positions, velocities, accelerations
- Energy features: combined motion magnitude
- **Total**: 199-dimensional feature vector per frame
- **Shape**: (num_frames, 199)

### Music Tokens
- **MIDI files**: Direct conversion to token sequence
- **Audio files**: Feature-based token estimation
  - Chroma features (pitch information)
  - MFCC (melody/energy information)
- **Token vocabulary** (256 tokens):
  - 0-127: Pitch (MIDI notes)
  - 128-255: Velocity (loudness)
  - 240-254: Duration/timing
  - 255: Padding/EOS

## Training Dynamics

1. **Epoch-wise progression**:
   - Train on all training samples
   - Validate on validation samples
   - Save checkpoint if validation improves
   - Learning rate decreases over time

2. **Loss convergence**:
   - Initial loss: ~5-6 (random predictions)
   - After 5 epochs: ~4-5 (model learning)
   - After 20+ epochs: ~3-4 (convergence)

3. **Checkpoint strategy**:
   - `best_model.pt`: Lowest validation loss
   - `epoch_005.pt`, `epoch_010.pt`: Snapshots for comparison
   - Resume training: Use `--checkpoint` flag

## Hardware Requirements

| Task | CPU | GPU |
|------|-----|-----|
| Data Download | ≤1GB | - |
| Data Preparation | 2-5GB RAM | - |
| Training (10 samples) | 8GB | 2GB VRAM |
| Training (100 samples) | 16GB | 4GB VRAM |

## After Training

Once training completes:

```bash
# Use trained model for inference
python generate.py test_video.mp4 --model checkpoints/best_model.pt

# Listen to generated music
python listen.py output_music.mid

# Export audio
python generate.py video.mp4 --export-audio --model checkpoints/best_model.pt
```

## Troubleshooting

See `TRAINING_GUIDE.md` for:
- Handling download issues
- Data format problems
- Out-of-memory errors
- Training not converging
- Model quality issues

## Key Files Summary

| File | Purpose |
|------|---------|
| `download_dataset.py` | Download from Google Drive |
| `prepare_data.py` | Extract features → NPZ files |
| `train.py` | Training loop |
| `src/trainer.py` | Dataset class + Trainer class |
| `src/music_generator.py` | Model architecture |
| `src/dance_extractor.py` | Pose detection |
| `configs/default.yaml` | Hyperparameters |
| `TRAINING_GUIDE.md` | Detailed reference |
| `START_TRAINING.md` | Quick start |

## Progress Tracking

The training will create logs with detailed progress:
- Dataset sizes
- Model architecture
- Hyperparameters used
- Loss values per epoch
- Checkpoint save events
- Total training time

Check `logs/training_YYYYMMDD_HHMMSS.log` during/after training.

## Next Steps

1. **Run the pipeline**:
   ```bash
   python download_dataset.py  # ~5-30 min (depends on dataset size)
   python prepare_data.py      # ~10-60 min (depends on video count)
   python train.py             # ~8-80 hours (depends on hardware)
   ```

2. **Monitor progress**:
   ```bash
   tail -f logs/training_*.log
   ```

3. **Test trained model**:
   ```bash
   python generate.py test_video.mp4 --model checkpoints/best_model.pt
   ```

4. **Evaluate results**:
   - Check loss curves in logs
   - Listen to generated MIDI
   - Compare with pre-training output

## Support

For issues:
1. Check `TRAINING_GUIDE.md` troubleshooting section
2. Review logs in `logs/` directory
3. Verify data format with `python -c "import numpy as np; np.load('data/prepared/train/train_0000.npz')"`
4. Test individual components:
   - Feature extraction: `python -c "from src.dance_extractor import DanceFeatureExtractor; ..."`
   - Data loading: `python -c "from src.trainer import DanceMusicDataset; ..."`

---

**You're all set! Ready to train your model with real dance-music data. Happy training! 🎵💃**
