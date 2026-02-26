# Training Setup Guide - Dance-to-Music Model

## Overview
This guide walks you through setting up your dataset and training the model with accurate results.

## Step 1: Download Dataset from Google Drive

Your dataset is at: https://drive.google.com/drive/folders/10YaioP6UV5EKvDRIDzrnCBwriXiWp5pK

### Option A: Manual Download
1. Open the Google Drive link in your browser
2. Download the entire folder to your computer
3. Extract if compressed

### Option B: Using rclone (Automated)
```bash
# Install rclone
choco install rclone  # Windows with Chocolatey

# Configure rclone for Google Drive
rclone config

# Download using rclone
rclone copy gdrive:/10YaioP6UV5EKvDRIDzrnCBwriXiWp5pK download_folder/
```

## Step 2: Organize Data Structure

Once downloaded, organize your files as follows:

```
c:\Users\knawf\finalyear\data\
├── raw\
│   ├── videos\           (your dance video files - .mp4, .avi)
│   └── music\            (corresponding MIDI files - .mid)
└── processed\            (will be created by prepare_data.py)
    ├── train\
    ├── val\
    └── test\
```

Use the provided setup script:
```bash
python setup_training_dirs.py --video <path-to-videos> --music <path-to-music>
```

## Step 3: Prepare Dataset

Prepare your raw videos and MIDI files for training:

```bash
python src/prepare_data.py \
    --video-dir data/raw/videos \
    --music-dir data/raw/music \
    --output-dir data/processed \
    --config configs/default.yaml
```

**What this does:**
- Extracts dance features (poses) from videos using MediaPipe
- Converts MIDI files to token sequences
- Aligns dance and music lengths
- Normalizes features
- Splits data into train (80%), validation (10%), test (10%)
- Saves as `.npz` files for fast loading

**Progress indication:**
- Shows processing for each video
- Saves feature dimensions: dance (T, 199), music (T,)
- Creates split files listing all samples

## Step 4: Verify Prepared Data

Check the prepared dataset:

```bash
python verify_dataset.py
```

This shows:
- Number of samples per split
- Feature shapes
- Data statistics

## Step 5: Configure Training

Edit `configs/default.yaml` for your hardware (optional):

```yaml
batch_size: 16              # Reduce to 8 if GPU memory limited
num_epochs: 50              # Increase for better quality
learning_rate: 1.0e-3       # Adjust based on convergence
```

**Recommended settings:**
- **Limited GPU (2-4GB):** batch_size=8, num_epochs=30
- **Good GPU (8GB+):** batch_size=16, num_epochs=50
- **CPU only:** batch_size=4, num_epochs=20

## Step 6: Train Model

Start training:

```bash
python train.py --config configs/default.yaml
```

Or with automatic device detection:

```bash
python train.py --config configs/default.yaml --device cuda
```

**What happens:**
- Loads training and validation data
- Initializes model (3.7M parameters)
- Trains for N epochs with learning rate warmup and cosine annealing
- Saves best model to `checkpoints/best_model.pt`
- Saves periodic checkpoints every 5 epochs
- Logs training/validation loss

## Step 7: Monitor Training

During training, you'll see:
```
Epoch 1/50
Training: [=====>          ] 50%, loss: 4.2341
Validating: [=========>      ] 75%, loss: 3.9821
Train loss: 4.2341, Val loss: 3.9821
```

**Keys to watch:**
- **Validation loss decreasing:** Model is learning ✓
- **Training loss > validation loss:** Normal (regularization) ✓
- **Loss plateauing:** May need more epochs or different LR
- **Loss NaN:** Reduce learning_rate or batch_size

## Step 8: Resume Training

If training is interrupted:

```bash
python train.py --config configs/default.yaml --checkpoint checkpoints/epoch_20.pt
```

## Step 9: Generate Music from Trained Model

After training, generate music:

```bash
# Using best model
python generate.py your_video.mp4 --model checkpoints/best_model.pt --listen

# Generate and save as MIDI
python generate.py your_video.mp4 --model checkpoints/best_model.pt --output my_music.mid

# Export as audio
python generate.py your_video.mp4 --model checkpoints/best_model.pt --export-audio my_music.wav
```

## Training Tips for Accurate Results

### 1. Data Quality
- Ensure videos and MIDI files are synchronized
- Videos should have clear, continuous dance movement
- MIDI files should represent the music played during dancing

### 2. Dataset Size
- **Minimum:** 20-50 pairs (basic training)
- **Good:** 100+ pairs (decent quality)
- **Excellent:** 500+ pairs (excellent quality)

### 3. Data Augmentation (if needed)
Current pipeline doesn't include augmentation. To add:
- Time stretch dance sequences (0.8x - 1.2x speed)
- Slight pose perturbations
- MIDI transposition

### 4. Training Duration
- First check (epoch 5): Quick convergence test
- Monitor validation loss:
  - Good: Decreases consistently
  - Bad: Plateaus or increases (overfitting)
  - Skip data or reduce batch_size

### 5. Hyperparameter Tuning
If results are poor:
```yaml
# Try these progressively
temperature: 1.2  # Increase randomness (was 1.0)
top_k: 100       # Increase diversity (was 40)
learning_rate: 5e-4  # Reduce if diverging (was 1e-3)
num_layers: 6    # Deeper model (was 4)
```

### 6. Post-Processing
Generated music can be improved with:
```python
from src.inference import MusicPostprocessor
midi = pretty_midi.PrettyMIDI('output.mid')
midi = MusicPostprocessor.apply_all(midi)
midi.write('output_processed.mid')
```

This applies:
- Quantization to valid note durations
- Velocity smoothing
- Note overlap removal

## Troubleshooting

### Problem: "No video files found"
- Check folder path: `data/raw/videos/`
- Verify file extensions: `.mp4`, `.avi`
- Ensure files are readable

### Problem: "No MIDI found for X.mp4"
- MIDI files should match video names
- Example: `dance1.mp4` → `dance1.mid`
- Check exact naming

### Problem: Training loss very high
- Reduce batch size (batch_size=8)
- Use smaller learning rate (learning_rate=5e-4)
- Check feature dimensions

### Problem: CUDA out of memory
```bash
# Reduce batch size in config
batch_size: 4  # was 16
```

### Problem: Training too slow
- Use CUDA: Install [PyTorch with CUDA](https://pytorch.org/get-started/locally/)
- Check: `print(torch.cuda.is_available())`

## Expected Results

With good training data and 50 epochs:
- **Validation loss:** ~2.0-3.0
- **Generated music:** 200-500 notes
- **Music diversity:** 30+ unique pitches
- **Audio quality:** Natural-sounding with harmonics/vibrato
- **Total training time:** 2-6 hours (GPU), 1-2 days (CPU)

## Next Steps

1. Download dataset from Google Drive
2. Run `setup_training_dirs.py` to organize data
3. Run `prepare_data.py` to create training dataset
4. Run `train.py` to train the model
5. Use `generate.py` to create music from trained model
6. Enjoy listening to dance-generated music!

For questions or issues, check the model's documentation or logs.
