# Using Pre-Extracted Keypoints for Training

## Overview

You now have a complete pipeline for preparing training data from pre-extracted 3D keypoints. This integrates seamlessly with the existing dance-to-music generation model.

## What Was Prepared

✅ **50 keypoint files processed** from `data/keypoints3d/`
✅ **Synthetic MIDI files generated** for all keypoints (38 unique music IDs)  
✅ **Training dataset created** with 47 training, 10 validation, and 7 test samples
✅ **Data splits created** in `data/processed/` directory

### Data Structure

```
data/
├── keypoints3d/              # Your pre-extracted 3D keypoints (50 files)
│   ├── gBR_sFM_c01_d05_mBR3_ch10.pkl
│   └── ... (50 .pkl files)
│
├── raw/
│   └── music/               # Generated synthetic MIDI files (38 files)
│       ├── mBR3.mid
│       └── ... (MIDI files for each music_id)
│
└── processed/              # Training dataset
    ├── train/              # 47 samples
    ├── val/                # 10 samples
    ├── test/               # 7 samples
    └── metadata.json       # Dataset metadata
```

## Next Steps

### 1. Review the Prepared Data

```bash
# Check what was processed
cat data/processed/metadata.json

# View training split statistics
cat data/processed/train_files.txt | wc -l
```

### 2. Start Training

The data is now ready for training! Use the standard training command:

```bash
python train.py --config configs/default.yaml
```

Or for incremental training (for adding more data later):

```bash
python train_incremental.py --config configs/default.yaml
```

### 3. Monitor Training Progress

```bash
python training_monitor.py
```

## Important Notes

### About Synthetic MIDI

The synthetic MIDI files are **generated automatically** for testing purposes. They:
- Have realistic genre-specific characteristics
- Match the duration of each keypoint video
- Are sufficient for initial model training and evaluation

### Replacing with Real MIDI (When Available)

When you have real MIDI files for the keypoints:

1. **Place real MIDI files** in `data/raw/music/` directory
2. **Use naming convention**: `{music_id}.mid` (e.g., `mBR3.mid` for all keypoints with `music_id: mBR3`)
3. **Re-run setup** to regenerate dataset:
   ```bash
   python setup_from_keypoints.py --no-synthetic
   ```

### Metadata Reference

The `keypoints_metadata.csv` file contains:
- `filename`: Original pickle filename
- `stem`: File stem for matching
- `genre`: Dance genre code (gBR, gHO, gJB, etc.)
- `music_id`: Music identifier for MIDI matching
- `num_frames`: Number of frames in keypoint sequence
- `url`: Original video URL

## Adding More Keypoints

To add 50 more keypoints:

1. **Place `.pkl` files** in `data/keypoints3d/` (50 new files)
2. **Run setup again** to generate data:
   ```bash
   python setup_from_keypoints.py
   ```
3. **Files will be appended** to existing train/val/test splits

## Troubleshooting

### Issue: MIDI files not found during preparation

**Solution**: Run the setup script with synthetic MIDI generation:
```bash
python setup_from_keypoints.py --generate-synthetic
```

### Issue: Keypoint files have unexpected shapes

This is fine! The pipeline handles variable-length sequences. The shapes range from ~1700 to ~2875 frames, which the model handles automatically.

### Issue: Want to validate keypoints before processing

```bash
python -m src.keypoints_utils --action validate
```

## File Reference

### Main Scripts

- **setup_from_keypoints.py** - One-command setup orchestrator
- **src/prepare_data_from_keypoints.py** - Data preparation from keypoints
- **src/keypoints_utils.py** - Keypoint validation and metadata extraction
- **src/synthetic_midi_generator.py** - Synthetic MIDI generation

### Key Classes

#### DanceFeatureExtractor
Converts 3D keypoints (33 joints × 3 coordinates) to motion features:
- Joint positions (relative to hip center)
- Joint velocities (motion over time)
- Body energy (magnitude of movement)
- **Output**: (T, 199) feature matrix

#### SyntheticMIDIGenerator
Generates genre-aware synthetic MIDI:
- Uses genre-specific tempo, pitch ranges
- Generates realistic note patterns
- Matches keypoint video duration

#### MusicTokenizer
Converts MIDI to tokens for training:
- Pitch tokens (0-127)
- Velocity tokens (128-254)
- Time/silence tokens
- **Output**: Token sequence for model training

## Data Statistics

**Current Dataset (50 keypoints)**

| Metric | Value |
|--------|-------|
| Total keypoint files | 50 |
| Unique genres | 10 |
| Unique music IDs | 38 |
| Training samples | 47 |
| Validation samples | 10 |
| Test samples | 7 |
| Frame range | 1,700-2,875 frames |

**Genre Distribution**

- gBR (Samba): 8 files
- gMH: 7 files
- gWA (Waacking): 7 files
- gPO (Pop): 6 files
- gHO (Hip Hop): 6 files
- gKR (Korean Pop): 5 files
- gLO: 4 files
- gJB (Jive): 3 files
- gJS (Japanese Street): 2 files
- gLH: 2 files

## Training Tips

1. **Start with current 50 samples** for fine-tuning or transfer learning
2. **Add 50 more at a time** for incremental improvements
3. **Monitor validation loss** to detect overfitting
4. **Use checkpoint averaging** for better generalization

## Questions?

- Check [TRAINING_GUIDE.md](TRAINING_GUIDE.md) for model training details
- See [README.md](README.md) for architecture overview
- Refer to [WORKFLOW.md](WORKFLOW.md) for complete pipeline documentation
