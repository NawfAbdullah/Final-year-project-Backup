# Quick Start: Train with Your Dataset

## Prerequisites
- Python 3.10+ with venv activated
- All packages installed: `pip install -r requirements.txt`
- Your dance videos and MIDI files downloaded

## Step 1: Download Your Dataset

Open https://drive.google.com/drive/folders/10YaioP6UV5EKvDRIDzrnCBwriXiWp5pK

Download the entire folder. Let's say it downloads to: `C:\Users\YourName\Downloads\dataset`

## Step 2: Quick Train (Automated)

Run the entire pipeline in one command:

```bash
python quick_train.py --video "C:\Users\YourName\Downloads\dataset\videos" --music "C:\Users\YourName\Downloads\dataset\music"
```

This will:
1. ✓ Organize your videos and MIDI files
2. ✓ Extract dance features and tokenize music
3. ✓ Prepare dataset for training
4. ✓ Start training automatically

## Step 3: Manual Steps (If Preferred)

### Step 3a: Organize Dataset
```bash
python setup_training_dirs.py --video "C:\path\to\videos" --music "C:\path\to\music"
```

### Step 3b: Verify Dataset
```bash
python verify_dataset.py
```

### Step 3c: Prepare Data
```bash
python src/prepare_data.py --video-dir data/raw/videos --music-dir data/raw/music
```

Estimated time: ~1 min per 5 videos (depending on video length and hardware)

### Step 3d: Train Model
```bash
python train.py --config configs/default.yaml
```

Or with explicit device:
```bash
python train.py --config configs/default.yaml --device cuda
```

Monitor the output:
```
Epoch 1/50
Training: [=====>        ] 50%, loss: 4.234
Validating: [=========>     ] 75%, loss: 3.982
Train loss: 4.2341, Val loss: 3.9821
```

Watch for **validation loss decreasing** = model learning ✓

## Step 4: Monitor Training

During training, checkpoints are saved:
- `checkpoints/best_model.pt` - Best model (lowest validation loss)
- `checkpoints/epoch_5.pt`, `epoch_10.pt`, etc. - Periodic checkpoints

Expected training time:
- **GPU (RTX 3060+):** 2-4 hours for 50 epochs
- **CPU:** 12-24 hours for 50 epochs

## Step 5: Generate Music from Trained Model

After training completes:

```bash
# Generate from video and listen immediately
python generate.py your_dance_video.mp4 --model checkpoints/best_model.pt --listen

# Save as MIDI
python generate.py your_dance_video.mp4 --model checkpoints/best_model.pt --output my_music.mid

# Save as audio (WAV)
python generate.py your_dance_video.mp4 --model checkpoints/best_model.pt --export-audio my_music.wav
```

## Tips for Accurate Results

### 1. Data Quality
- **Videos:** Clear, continuous dance with visible movement
- **MIDI:** Should match the music in the videos
- **Synchronization:** Video and MIDI should be time-aligned

### 2. Data Quantity
- **10-20 samples:** Quick test, low quality
- **50-100 samples:** Good quality
- **200+ samples:** Excellent quality

### 3. Training Adjustments

If results are poor:

**Edit `configs/default.yaml`:**
```yaml
# Increase model capacity
num_layers: 6  # was 4
embedding_dim: 512  # was 256

# Improve generation diversity
temperature: 1.2  # was 1.0
top_k: 100  # was 40

# Longer training
num_epochs: 100  # was 50
```

Then retrain:
```bash
python train.py
```

### 4. Monitor Validation Loss

```
Epoch 1: Train=4.234, Val=3.982
Epoch 2: Train=3.891, Val=3.654  ✓ Good
Epoch 3: Train=3.453, Val=3.456
Epoch 4: Train=3.012, Val=3.521  ⚠ Validation increasing (overfitting)
```

If validation loss increases, you can:
- Reduce batch_size to 8 or 4
- Stop training at previous epoch
- Add regularization

### 5. Resume from Checkpoint

If training is interrupted:
```bash
python train.py --checkpoint checkpoints/epoch_20.pt
```

## Troubleshooting

### "No video files found"
```bash
# Check folder path has videos
dir "data/raw/videos"

# Videos should be .mp4, .avi, .mov
```

### "No MIDI found for X.mp4"
Ensure file names match:
```
data/raw/videos/dance1.mp4  →  data/raw/music/dance1.mid
data/raw/videos/dance2.mp4  →  data/raw/music/dance2.mid
```

### CUDA out of memory
Edit `configs/default.yaml`:
```yaml
batch_size: 8  # reduce from 16
```

### Training loss not decreasing
```yaml
learning_rate: 5.0e-4  # reduce from 1.0e-3
batch_size: 8
num_layers: 4  # keep model smaller
```

### Very slow training (CPU)
Consider:
1. Using GPU (install CUDA)
2. Reducing batch_size to 2-4
3. Reducing epochs to 20-30

## What Each Script Does

| Script | Purpose |
|--------|---------|
| `quick_train.py` | Automated full pipeline |
| `setup_training_dirs.py` | Organize downloads |
| `verify_dataset.py` | Check dataset validity |
| `src/prepare_data.py` | Extract features & tokenize |
| `train.py` | Train model |
| `generate.py` | Generate music from video |

## Expected Results After Training

With 100+ good samples and 50 epochs:

- **Validation loss:** ~2.0-3.0
- **Generated music:** 200-500 notes per video
- **Music quality:** Natural, diverse, follows dance rhythm
- **Model:** Can generate from new dance videos ✓

## Support

Check documentation:
- `TRAINING_SETUP.md` - Detailed training guide
- `README.md` - Project overview
- `WORKFLOW.md` - How the system works

Enjoy training! 🎵🕺
