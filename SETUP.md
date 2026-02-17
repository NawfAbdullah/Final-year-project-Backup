# Installation and Environment Setup Guide

## Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA 11.8+ for GPU support

## Step-by-Step Installation

### 1. Clone or Download Project

```bash
cd c:\Users\knawf\finalyear
```

### 2. Create Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
# Check PyTorch
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'GPU available: {torch.cuda.is_available()}')"

# Check MediaPipe
python -c "import mediapipe; print('MediaPipe imported successfully')"

# Check other key packages
python -c "import cv2, librosa, pretty_midi; print('All packages OK')"
```

## GPU Setup (Optional but Recommended)

### For NVIDIA GPUs:

```bash
# Install CUDA-enabled PyTorch
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Verify GPU:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## Environment Troubleshooting

### Issue: "No module named 'torch'"
**Solution:** Reinstall PyTorch:
```bash
pip install torch torchvision torchaudio
```

### Issue: "MediaPipe not found"
**Solution:** Reinstall MediaPipe:
```bash
pip install --upgrade mediapipe
```

### Issue: "CUDA out of memory"
**Solution:** Reduce batch size in `configs/default.yaml`:
```yaml
batch_size: 8  # Reduce from 16
```

### Issue: "OpenCV import error"
**Solution:** Reinstall OpenCV:
```bash
pip uninstall opencv-python -y
pip install opencv-python
```

## Running the Project

### 1. Start Jupyter Notebook (Optional)

```bash
jupyter notebook
# Then open notebooks/dance_to_music_example.ipynb
```

### 2. Prepare Data

```bash
python src/prepare_data.py --video-dir data/raw/videos --music-dir data/raw/music
```

### 3. Train Model

```bash
python train.py --config configs/default.yaml
```

### 4. Generate Music

```bash
python generate.py your_dance_video.mp4 --output music.mid
```

## Dependencies Overview

| Package | Purpose |
|---------|---------|
| torch | Deep learning framework |
| torchvision | Image processing utilities |
| torchaudio | Audio processing utilities |
| mediapipe | Pose detection from video |
| opencv-python | Video processing |
| librosa | Audio analysis |
| scipy | Scientific computing |
| numpy | Numerical computing |
| scikit-learn | ML utilities |
| pretty_midi | MIDI file handling |
| pyyaml | Configuration files |
| matplotlib | Visualization |
| pandas | Data manipulation |

## Project Directory Structure

```
c:\Users\knawf\finalyear\
├── src/                      # Source code
│   ├── __init__.py
│   ├── dance_extractor.py    # Dance feature extraction
│   ├── music_generator.py    # Music generation models
│   ├── music_encoder.py      # MIDI encoding
│   ├── trainer.py            # Training pipeline
│   ├── inference.py          # Inference pipeline
│   ├── prepare_data.py       # Data preparation
│   └── utils.py              # Utilities
├── configs/                  # Configuration files
│   └── default.yaml
├── models/                   # Model checkpoints (after training)
├── data/                     # Data directory
│   ├── raw/
│   │   ├── videos/          # Dance videos
│   │   └── music/           # MIDI files
│   └── processed/           # Processed features
├── notebooks/               # Jupyter notebooks
│   └── dance_to_music_example.ipynb
├── requirements.txt         # Python dependencies
├── train.py                 # Training script
├── generate.py              # Generation script
├── README.md               # Full documentation
└── QUICKSTART.md           # Quick reference
```

## Development Setup

### Using VS Code:

1. Open the project folder
2. Install "Python" extension
3. Select interpreter from the `venv` folder
4. Install "Jupyter" extension for notebooks

### Using PyCharm:

1. Open project folder
2. Configure Python interpreter to use `venv/Scripts/python.exe`
3. Install Jupyter plugin if needed

## Next Steps

1. Follow the QUICKSTART.md guide
2. Run the example notebook: `notebooks/dance_to_music_example.ipynb`
3. Prepare your dataset of dance videos and music
4. Train the model on your data
5. Generate music from new dance videos

## Support

For issues:
1. Check error messages in console
2. Review README.md and QUICKSTART.md
3. Inspect the example notebook
4. Verify all dependencies are installed: `pip list`
