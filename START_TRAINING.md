# Quick Start: Train Your Model

## 3 Simple Commands

```bash
# 1. Download your dataset from Google Drive
python download_dataset.py

# 2. Extract features from videos and music
python prepare_data.py

# 3. Train the model
python train.py
```

That's it! Training will start automatically and save checkpoints to `checkpoints/`.

## What Happens

- **Step 1**: Downloads dance videos and music from your Google Drive folder
- **Step 2**: Extracts pose features from videos and tokens from music
- **Step 3**: Trains the model for 50 epochs, saving the best model

## Monitor Training

Watch the progress in real-time:
```bash
# In a separate terminal, view logs
tail -f logs/training_*.log
```

## Use Your Trained Model

Once training completes:

```bash
# Generate music from a test video
python generate.py test_video.mp4 --model checkpoints/best_model.pt

# Listen to the output
python listen.py output_music.mid
```

## Common Issues & Fixes

| Issue | Fix |
|-------|-----|
| "Data not found" | Run `python download_dataset.py` first |
| Out of memory | Add `--batch-size 4` to train.py |
| Training slow | This is normal for CPU; use GPU if available |
| No data pairs found | Ensure videos and music are together: `video.mp4` + `music.wav` |

## Customize Training

Edit `configs/default.yaml` to change:
- `batch_size`: 8 → 4 (slower, less memory) or 16 (faster, more memory)
- `num_epochs`: 50 → 20 (train less) or 100 (train more)
- `learning_rate`: 0.001 → adjust convergence speed

Or override with flags:
```bash
python train.py --batch-size 4 --epochs 30 --learning-rate 0.0005
```

## What to Expect

- Training time: 8 hours (CPU, 10 videos) to 80 hours (CPU, 100 videos)
- Loss will decrease each epoch
- Best model saved automatically
- Logs saved to `logs/` for review

For detailed guidance, see [TRAINING_GUIDE.md](TRAINING_GUIDE.md)
