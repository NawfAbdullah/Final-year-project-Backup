"""
Quick start guide for training and generating music from dance videos
"""

# 🎵 Dance-to-Music Model - Quick Training Guide

## ⚡ Quick Start (3 Steps)

### 1. **Prepare Your Data** (One-time)
```bash
python prepare_data.py --video-dir "path/to/videos" --music-dir "path/to/music"
```

### 2. **Train the Model**
```bash
python train_simple.py
```

This will:
- Load your prepared data
- Train the model for 50 epochs
- Save the best model automatically
- Show clean progress output
- Stop early if no improvement after 10 epochs

### 3. **Generate Music from Dance**
```bash
python generate_simple.py your_dance_video.mp4 --output output_music.mid
```

---

## 📊 Training Details

### What the training script does:
- **Extracts dance features** from videos (poses, motion, energy)
- **Encodes dance conditions** to guide music generation
- **Trains a Transformer model** to generate music tokens
- **Validates** on held-out data
- **Saves checkpoints** automatically (best model + every 5 epochs)

### Key hyperparameters (in `train_simple.py`):
```python
epochs = 50                    # Number of training epochs
batch_size = 16               # Samples per batch
learning_rate = 1e-3          # Learning rate
early_stopping_patience = 10  # Stop if no improvement for 10 epochs
```

### Expected training time:
- With GPU: ~5-10 minutes per epoch (50-100 minutes total)
- With CPU: ~30-60 minutes per epoch (many hours total)

### What the output means:
```
Epoch | Train Loss | Val Loss | Status
      | 2.5432     | 2.4521   |          <- Training loss decreasing
      | 2.1234     | 2.0012   | ✓ BEST  <- New best model saved
      | 2.0145     | 1.9876   | ✓ BEST
      | 1.8234     | 1.7654   |          <- Val loss not improving
      | 1.7123     | 1.7892   |
⏹️  Early stopping at epoch 15   <- Stops early if no improvement
```

---

## 🎹 Music Generation Details

### How generation works:
1. **Extract dance features** from your video (33 body keypoints + motion)
2. **Encode the dance** into a condition vector
3. **Generate music tokens** one at a time, conditioned on the dance
4. **Convert tokens to MIDI** with proper timing and velocity

### Example generation:
```bash
# Generate music from one video
python generate_simple.py dance1.mp4

# Save to custom output file
python generate_simple.py dance1.mp4 --output my_music.mid

# Use different model checkpoint
python generate_simple.py dance1.mp4 --checkpoint checkpoints/epoch_30.pt
```

---

## 📁 File Structure

```
checkpoints/
  ├── best_model.pt          ← Use this for generation
  ├── epoch_05.pt
  ├── epoch_10.pt
  └── epoch_50.pt

data/
  └── processed/
      ├── train/
      ├── val/
      └── test/
```

---

## 🔧 Advanced Customization

### Change model architecture:
Edit `configs/default.yaml`:
```yaml
num_layers: 4        # More layers = better but slower
num_heads: 8         # More attention heads
hidden_dim: 512      # Larger dimension = better but uses more memory
```

### Change training parameters:
Edit `train_simple.py` (top of file):
```python
epochs = 100              # Train longer for better results
batch_size = 32           # Larger batch = more stable but needs more VRAM
learning_rate = 5e-4      # Smaller = slower training but more stable
early_stopping_patience = 15  # Stop later for more training
```

---

## 🐛 Common Issues & Solutions

### Issue: "Data not found"
**Solution:** Run `python prepare_data.py` first

### Issue: "Out of memory" error
**Solution:** 
- Reduce `batch_size` in `train_simple.py`
- Reduce `hidden_dim` in `configs/default.yaml`

### Issue: High training loss / Bad music quality
**Solutions:**
- Make sure you have enough training data (100+ samples minimum)
- Train longer (increase `epochs`)
- Check data quality (dance videos should show clear movements)

### Issue: Very slow training
**Solution:**
- Use GPU: Install CUDA if not already installed
- Reduce `batch_size` (paradoxically faster with smaller batches on CPU)
- Reduce model size in config

---

## 📈 Monitoring Training

### Watch for:
1. **Train loss decreasing** - Model learning
2. **Val loss following train loss** - Good generalization
3. **Val loss diverging from train** - Overfitting (reduce model size or add regularization)

### Example good training:
```
Epoch 1:  Train: 2.54  Val: 2.45
Epoch 2:  Train: 2.12  Val: 2.00  ✓ BEST
Epoch 3:  Train: 1.95  Val: 1.87  ✓ BEST
Epoch 4:  Train: 1.87  Val: 1.92
Epoch 5:  Train: 1.82  Val: 1.98
→ Stops at epoch 5 (early stopping)
```

---

## 🎮 Different Training Strategies

### Quick test (5 minutes):
```python
# In train_simple.py
epochs = 3
batch_size = 32
```

### Standard training (1 hour):
```python
epochs = 30
batch_size = 16
```

### High quality training (4+ hours):
```python
epochs = 100
batch_size = 8
learning_rate = 5e-4
early_stopping_patience = 20
```

---

## 💾 Saving Your Work

Models are automatically saved:
- **Best model**: `checkpoints/best_model.pt` (always, during training)
- **Periodic**: `checkpoints/epoch_XX.pt` (every 5 epochs)

To resume training:
```python
# In train_simple.py, add at the start:
# trainer.load_checkpoint("checkpoints/best_model.pt")
```

---

## 🎵 Converting to Other Formats

After generating MIDI, you can convert to other formats:

```bash
# MIDI to MP3 (using MuseScore or other tools)
# MIDI to WAV (using FluidSynth)
# MIDI to notation (using MuseScore GUI)
```

---

## 📞 Debugging

If something goes wrong, add print statements to understand the flow:

```python
# In train_simple.py, after "print(f"   Train samples: {len(train_dataset)}")"
for batch in train_loader:
    print(f"Dance shape: {batch['dance_features'].shape}")
    print(f"Music shape: {batch['music_tokens'].shape}")
    break  # Just check first batch
```

---

## ✨ Tips for Best Results

1. **Use good training data**
   - Clear dance movements
   - Synchronized music
   - Variety of styles

2. **Train long enough**
   - More epochs = better (up to a point)
   - Let early stopping do its job

3. **Good hyperparameters**
   - Keep learning rate moderate (1e-3 to 1e-4)
   - Batch size 8-32 (depends on GPU memory)
   - Warmup helps at the start

4. **Monitor during training**
   - Watch losses decrease
   - Check generated music quality
   - Adjust if needed

---

Happy training! 🎉
