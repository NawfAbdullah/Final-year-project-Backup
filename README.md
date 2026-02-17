# README - Dance-to-Music Generation Model

## Overview

This is a deep learning system that generates symbolic music (MIDI) from human dance videos using the XMusic framework as inspiration. The model combines:

1. **Dance Feature Extraction** - Uses MediaPipe to extract pose keypoints and compute motion features from video
2. **Dance Encoding** - Encodes dance features into a compact condition vector using attention-based encoder
3. **Music Generation** - Uses a Transformer-based decoder to generate music tokens conditioned on dance

## Architecture

### Dance Feature Extraction (`dance_extractor.py`)
- **MediaPipe Pose Detection**: Extracts 33 body landmarks per frame
- **Motion Features**: Computes positions, velocities, accelerations, body energy, limb lengths, and angular features
- **Temporal Smoothing**: Applies smoothing for noise reduction

### Dance Condition Encoder (`music_generator.py`)
- **Temporal Encoder**: MLP layers to encode individual frames
- **Multi-head Attention**: Aggregates temporal information to understand global dance patterns
- **Condition Projection**: Creates compact dance condition vectors

### Music Generator (`music_generator.py`)
- **MusicTransformer**: Autoregressive transformer decoder
- **Causal Masking**: Ensures each token only attends to previous tokens
- **Dance Conditioning**: Incorporates dance information via cross-attention with condition memory
- **Token Generation**: Generates music tokens autoregressively with temperature and top-k sampling

### Music Tokenization (`music_encoder.py`)
- **MIDI to Tokens**: Converts MIDI events to discrete tokens
  - Pitch tokens (0-127)
  - Velocity tokens (128-254)
  - Time delta tokens (255-510)
- **Tokens to MIDI**: Reconstructs MIDI from generated tokens

## Installation

```bash
pip install -r requirements.txt
```

Required packages:
- PyTorch (torch, torchvision, torchaudio)
- MediaPipe (for pose detection)
- pretty_midi (for MIDI handling)
- librosa (for audio analysis)
- transformers (for model architecture)

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   ├── dance_extractor.py      # Dance feature extraction
│   ├── music_generator.py      # Core generation models
│   ├── music_encoder.py        # MIDI encoding/decoding
│   ├── trainer.py              # Training pipeline
│   ├── inference.py            # Inference pipeline
│   └── utils.py                # Utility functions
├── configs/
│   └── default.yaml            # Default configuration
├── models/                     # Saved model checkpoints
├── data/
│   ├── raw/                    # Raw video files
│   ├── processed/              # Extracted features
│   ├── train/                  # Training data
│   ├── val/                    # Validation data
│   └── test/                   # Test data
├── notebooks/                  # Jupyter notebooks
├── requirements.txt
└── README.md
```

## Usage

### 1. Extract Dance Features from Video

```python
from src.dance_extractor import DanceFeatureExtractor
import numpy as np

extractor = DanceFeatureExtractor(fps=30)
pose_sequence, frames = extractor.extract_pose_sequence("dance_video.mp4")
dance_features = extractor.compute_motion_features(pose_sequence)

# Save features
np.save("dance_features.npy", dance_features)
```

### 2. Prepare Training Data

```python
from src.utils import create_dance_music_datapoint

# Create paired dataset
create_dance_music_datapoint(
    "dance_features.npy",
    "music.mid",
    "data/processed/sample.npz"
)
```

### 3. Train the Model

```bash
python -m src.trainer --config configs/default.yaml
```

Or in Python:
```python
from src.trainer import train_model

train_model('configs/default.yaml')
```

### 4. Generate Music from Dance

```python
from src.inference import DanceToMusicInference

generator = DanceToMusicInference(
    model_path='checkpoints/best_model.pt',
    config_path='configs/default.yaml'
)

# Generate from video directly
midi = generator.generate_from_video(
    'dance_video.mp4',
    save_path='generated_music.mid',
    temperature=1.0,
    top_k=40
)
```

Or from command line:
```bash
python -m src.inference dance_video.mp4 \
    --model checkpoints/best_model.pt \
    --config configs/default.yaml \
    --output music.mid \
    --temperature 1.0
```

### 5. Post-process Generated Music

```python
from src.inference import MusicPostprocessor

# Apply post-processing for better quality
midi = MusicPostprocessor.apply_all(midi)
midi.write('output.mid')
```

## Feature Details

### Dance Features (199-dimensional)

1. **Position Features (99D)**: Normalized pose keypoints relative to hip center
   - 33 joints × 3 coordinates

2. **Velocity Features (99D)**: Frame-to-frame position changes
   - Captures movement speed and direction

3. **Acceleration Features (99D)**: Changes in velocity
   - Captures movement fluidity

4. **Body Energy (1D)**: Magnitude of motion across all joints
   - Reflects movement intensity

5. **Limb Lengths (10D)**: Distances between connected joints
   - Structural features

6. **Angular Features (4D)**: Joint angles
   - Arm and leg flexion/extension

### Music Tokens

- **Pitch tokens** (0-127): MIDI note pitch
- **Velocity tokens** (128-254): Note dynamics
- **Time tokens** (255-510): Duration between events
- **Padding token** (511): Sequence padding
- **EOS token** (512): End of sequence

## Training Details

- **Optimizer**: AdamW with weight decay
- **Learning Rate Schedule**: Linear warmup + cosine annealing
- **Loss Function**: Cross-entropy with padding token ignored
- **Gradient Clipping**: Norm-based clipping at 1.0

## Model Parameters

- **Dance Encoder**: ~100K parameters
- **Music Transformer**: ~15M parameters (4-layer, 8-head)
- **Total**: ~15.1M parameters

## Generation Parameters

- **Temperature**: Controls randomness (0.1-2.0)
- **Top-K**: Filters tokens to top K probabilities (20-100)
- **Max Length**: Generated sequence length (256-2048)

## Results

The model learns to generate musically coherent sequences that correlate with dance movement intensity and tempo.

Evaluation metrics:
- Token-level accuracy
- Musical coherence (pitch smoothness, rhythm consistency)
- Dance-music correlation analysis

## References

- XMusic: Towards a Generalized and Controllable Symbolic Music Generation Framework
- MediaPipe: Cross-platform gesture recognition framework
- Attention Is All You Need (Vaswani et al., 2017)

## Future Improvements

1. **Multi-instrument Support**: Generate music for multiple instruments
2. **Style Control**: Add style embeddings for different music genres
3. **Longer Sequences**: Extended context using recurrence or hierarchical models
4. **Rhythm Preservation**: Explicit rhythm tracking and generation
5. **Audio Synthesis**: End-to-end audio generation from MIDI
6. **Real-time Generation**: Optimize for real-time inference
7. **Dataset Augmentation**: Synthetic dance-music pairs

## License

MIT

## Contact

For questions or suggestions, please open an issue on the project repository.
