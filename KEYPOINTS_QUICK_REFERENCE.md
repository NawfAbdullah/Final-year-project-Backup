# Quick Reference - Keypoints Pipeline Commands

## One-Command Setup

```bash
# Complete setup (validate, generate synthetic MIDI, prepare data)
python setup_from_keypoints.py

# Setup without synthetic MIDI (when you have real MIDI files)
python setup_from_keypoints.py --no-synthetic
```

## Validation & Inspection

```bash
# Validate all keypoint files
python -m src.keypoints_utils --action validate

# Extract metadata (creates keypoints_metadata.csv)
python -m src.keypoints_utils --action metadata

# Create MIDI mapping template for manual assignment
python -m src.keypoints_utils --action mapping

# Run all checks
python -m src.keypoints_utils --action all
```

## Data Preparation

```bash
# Prepare dataset from keypoints (automatic with setup_from_keypoints.py)
python -m src.prepare_data_from_keypoints \
  --keypoints-dir data/keypoints3d \
  --music-dir data/raw/music \
  --output-dir data/processed

# With custom split ratios
python -m src.prepare_data_from_keypoints \
  --keypoints-dir data/keypoints3d \
  --music-dir data/raw/music \
  --output-dir data/processed \
  --test-split 0.15 \
  --val-split 0.15
```

## MIDI Generation

```bash
# Generate synthetic MIDI files (automatic with setup_from_keypoints.py)
python -m src.synthetic_midi_generator \
  --keypoints-dir data/keypoints3d \
  --output-dir data/raw/music

# Force regenerate (overwrite existing)
python -m src.synthetic_midi_generator \
  --keypoints-dir data/keypoints3d \
  --output-dir data/raw/music \
  --force
```

## Training

```bash
# Start training (after preparation)
python train.py --config configs/default.yaml

# Incremental training (add new data to existing model)
python train_incremental.py --config configs/default.yaml

# Monitor training progress
python training_monitor.py

# Quick training test (1 epoch)
python quick_train.py
```

## Data Inspection

```bash
# Check prepared data splits
python -c "
import numpy as np
import glob

for split in ['train', 'val', 'test']:
    files = glob.glob(f'data/processed/{split}/*.npz')
    print(f'{split}: {len(files)} samples')
    if files:
        data = np.load(files[0])
        print(f'  Example: dance shape {data[\"dance_features\"].shape}, music {data[\"music_tokens\"].shape}')
"

# Read metadata
python -c "import json; print(json.dumps(json.load(open('data/processed/metadata.json')), indent=2))"
```

## Incremental Dataset Updates

```bash
# When adding 50+ NEW keypoint files to data/keypoints3d/:

# Option 1: Automatic (recommended)
python setup_from_keypoints.py  # Automatically adds to existing splits

# Option 2: Custom splits
python setup_from_keypoints.py \
  --keypoints-dir data/keypoints3d \
  --output-dir data/processed \
  --test-split 0.1 \
  --val-split 0.1
```

## Common Workflows

### Fresh Start
```bash
# 1. Have keypoints in data/keypoints3d/
# 2. Run single command
python setup_from_keypoints.py

# 3. Start training
python train.py --config configs/default.yaml
```

### Adding More Data (50 more keypoints)
```bash
# 1. Download new 50 keypoint files to data/keypoints3d/
# 2. Re-run setup (will add to existing splits)
python setup_from_keypoints.py

# 3. Continue training
python train_incremental.py --config configs/default.yaml
```

### Using Real MIDI Instead of Synthetic
```bash
# 1. Place .mid files in data/raw/music/
#    with naming: {music_id}.mid (e.g., mBR3.mid)

# 2. Re-prepare without synthetic generation
python setup_from_keypoints.py --no-synthetic

# 3. Train as normal
python train.py --config configs/default.yaml
```

## File Locations

| Item | Location |
|------|----------|
| Input keypoints | `data/keypoints3d/*.pkl` |
| Generated MIDI | `data/raw/music/*.mid` |
| Processed data | `data/processed/{train,val,test}/*.npz` |
| Metadata | `data/processed/metadata.json` |
| Statistics | `keypoints_metadata.csv` |
| MIDI mapping | `midi_mapping.json` |
| Models | `checkpoints/*.pt` |
| Logs | `logs/` |

## Environment Setup

```bash
# Activate virtual environment (if using venv)
.\.venv\Scripts\Activate.ps1

# Install/update requirements
pip install -r requirements.txt

# Verify setup
python -c "import torch, mediapipe, pretty_midi; print('✓ All dependencies installed')"
```

## Performance Tips

- Dataset with 50 samples: ~15-30 min per epoch for training
- With synthetic MIDI: Suitable for model development
- For production: Use real MIDI when available
- Batch size: Default 32 (adjust in configs/default.yaml)
- Learning rate: Default 1e-3 (reduce if loss doesn't decrease)

## Troubleshooting

```bash
# Check if keypoints are valid
python -m src.keypoints_utils --action validate

# Verify MIDI files are created
dir data/raw/music/*.mid

# Check prepared data
python -c "import numpy as np; d=np.load('data/processed/train/gBR_sFM_c01_d05_mBR3_ch10.npz'); print(f'Dance: {d[\"dance_features\"].shape}, Music: {d[\"music_tokens\"].shape}')"

# Test the pipeline end-to-end
python train.py --config configs/default.yaml --num-epochs 1
```

## Notes

- Variable frame lengths are handled automatically (1,700-2,875 frames)
- Sequences are aligned to shortest length (conservative approach)
- Synthetic music is deterministic (reproducible)
- All paths use backward-compatible naming conventions
- Metadata preserved in .npz files for future reference
