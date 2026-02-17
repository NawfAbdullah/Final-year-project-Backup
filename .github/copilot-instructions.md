"""
Project-specific Copilot instructions for the Dance-to-Music Generation Model
"""

# Dance-to-Music Generation Model - Development Guide

## Project Overview
This project implements a deep learning model that generates symbolic music (MIDI) from human dance videos. It combines:
- Dance feature extraction using MediaPipe pose detection
- Deep learning models (Transformer-based) for music generation
- MIDI encoding/decoding for music representation

## Key Components

### 1. Dance Feature Extraction (`src/dance_extractor.py`)
- Extracts 33 body keypoints per frame using MediaPipe
- Computes motion features: positions, velocities, accelerations, energy
- Returns (T, 199) feature matrices

### 2. Music Generation Model (`src/music_generator.py`)
- `DanceConditionEncoder`: Encodes dance to condition vectors
- `MusicTransformer`: Generates music tokens conditioned on dance
- `DanceToMusicModel`: Complete pipeline

### 3. MIDI Handling (`src/music_encoder.py`)
- `MusicTokenizer`: Converts between MIDI and token sequences
- `MusicalAnalyzer`: Extracts musical features

### 4. Training (`src/trainer.py`)
- `DanceMusicDataset`: PyTorch dataset for paired data
- `Trainer`: Training loop with validation

### 5. Inference (`src/inference.py`)
- `DanceToMusicInference`: End-to-end inference pipeline
- `MusicPostprocessor`: Post-processing for quality improvement

## Configuration
All settings are in `configs/default.yaml`:
- Model architecture: embedding_dim, num_layers, num_heads
- Training: batch_size, learning_rate, num_epochs
- Data: max_dance_length, max_music_length
- Inference: temperature, top_k

## Development Workflow

### Adding New Features
1. If adding dance features: Modify `DanceFeatureExtractor.compute_motion_features()`
2. If modifying model: Update `DanceToMusicModel` and config
3. If changing MIDI encoding: Update `MusicTokenizer`

### Running Tasks
- **Prepare data**: `python src/prepare_data.py --video-dir ... --music-dir ...`
- **Train model**: `python train.py --config configs/default.yaml`
- **Generate music**: `python generate.py video.mp4 --output music.mid`
- **Development**: Use `notebooks/dance_to_music_example.ipynb`

### Testing
- Verify imports: Import each src module in Python
- Test pipeline: Run the example notebook
- Check outputs: Generated MIDI files should be valid

## Code Style
- Use type hints for functions
- Include docstrings with Args/Returns
- Follow PEP 8 conventions
- Logging for important steps

## Common Tasks

### Extract features from video
```python
from src.dance_extractor import DanceFeatureExtractor
extractor = DanceFeatureExtractor()
pose_seq, frames = extractor.extract_pose_sequence("video.mp4")
features = extractor.compute_motion_features(pose_seq)
```

### Generate music
```python
from src.inference import DanceToMusicInference
gen = DanceToMusicInference('model.pt', 'config.yaml')
midi = gen.generate_from_video('dance.mp4')
```

### Post-process MIDI
```python
from src.inference import MusicPostprocessor
midi = MusicPostprocessor.apply_all(midi)
midi.write('output.mid')
```

## Debugging Tips
1. Check feature shapes: (T, 199) for dance, (vocab_size,) for music
2. Verify MIDI files: Use `pretty_midi.PrettyMIDI('file.mid').instruments`
3. Monitor training: Watch validation loss in logs
4. Test generation: Try different temperature/top_k values
