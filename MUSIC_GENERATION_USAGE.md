# 🎵 Music Generation from Dance Videos - User Guide

This guide shows you how to generate music from dance videos using the trained Dance-to-Music model.

## Quick Start (Easiest)

### For Quick Generation:
```bash
python quick_generate.py your_dance_video.mp4
```

This will:
1. Load the trained model
2. Extract dance features from the video
3. Generate music
4. Apply post-processing
5. Save output as `your_dance_video_music.mid`

### Specifying Output File:
```bash
python quick_generate.py dance.mp4 output.mid
```

---

## Advanced Generation

Use `generate_music_from_video.py` for more control:

```bash
python generate_music_from_video.py dance.mp4 --output music.mid --temperature 0.8
```

### Command-Line Options:

```
Positional Arguments:
  video                    Path to input dance video (required)

Optional Arguments:
  --output, -o PATH        Path to save output MIDI file
                          (default: based on video name)
  
  --model, -m PATH        Path to trained model checkpoint
                          (default: checkpoints/best_model.pt)
  
  --config, -c PATH       Path to config file
                          (default: configs/default.yaml)
  
  --temperature, -t FLOAT Temperature for sampling
                          0.5 = conservative/repetitive
                          1.0 = balanced (default)
                          1.5+ = creative/diverse
  
  --top-k INT             Top-k sampling parameter
                          Controls vocabulary diversity
                          (default: 40)
  
  --no-postprocessing     Skip post-processing step
  
  --save-frames          Save extracted video frames
  
  --frames-dir DIR       Directory to save frames
```

---

## Examples

### 1. Basic Usage (Auto-detect best model)
```bash
python generate_music_from_video.py dance.mp4
```

### 2. Creative Mode (Higher temperature = more variation)
```bash
python generate_music_from_video.py dance.mp4 --temperature 1.5
```

### 3. Conservative Mode (Lower temperature = more repetitive)
```bash
python generate_music_from_video.py dance.mp4 --temperature 0.5
```

### 4. Using a Specific Checkpoint
```bash
python generate_music_from_video.py dance.mp4 --model checkpoints/epoch_30.pt
```

### 5. No Post-processing (Keep raw generation)
```bash
python generate_music_from_video.py dance.mp4 --no-postprocessing
```

### 6. Custom Output Location
```bash
python generate_music_from_video.py dance.mp4 --output ./output/my_music.mid
```

---

## Temperature Guide

**Temperature** controls the creativity of music generation:

| Temperature | Effect | Use Case |
|:---:|:---|:---|
| **0.5** | Conservative, high repetition | Background music, loops |
| **0.8** | Slightly conservative, structured | Most general use |
| **1.0** | Balanced, natural variation | Default, recommended |
| **1.2** | More creative, diverse notes | Dancing with varied moves |
| **1.5+** | Highly creative, experimental | Exploring possibilities |

---

## Supported Video Formats

The script supports these video formats:
- **MP4** (.mp4) - Most common, recommended
- **AVI** (.avi)
- **MOV** (.mov) - QuickTime format
- **MKV** (.mkv)
- **FLV** (.flv)
- **WMV** (.wmv)

### Video Requirements:
- **Minimum**: 10 frames
- **Resolution**: 480p+ recommended
- **Visible pose**: Clear body visibility for pose detection
- **Format**: Any standard 3D video codec

---

## Generated Output

### MIDI File Information:
- **Format**: Standard MIDI file (.mid)
- **Playable in**: DAWs (FL Studio, Ableton, Logic Pro, etc.)
- **Contains**: Multiple instrument tracks with notes, velocities, and timing
- **Duration**: Matches or extends video duration depending on generation parameters

### Post-Processing Applied:
1. **Quantization**: Aligns notes to timing grid
2. **Short Note Removal**: Removes notes < 50ms duration
3. **Velocity Smoothing**: Smooths velocity changes for natural feel

---

## Directory Structure

```
.
├── generate_music_from_video.py  ← Full-featured generation script
├── quick_generate.py              ← Simple quick-use script
├── checkpoints/
│   ├── best_model.pt             ← Best trained model (used by default)
│   ├── epoch_005.pt              ← Checkpoints from training
│   └── ...
├── configs/
│   └── default.yaml              ← Model configuration
├── data/
│   ├── raw/                       ← Raw video/audio/keypoints
│   └── processed/                 ← Processed training data
├── logs/                          ← Log files
└── output/                        ← Generated MIDI files (optional)
```

---

## Troubleshooting

### Error: "Video file not found"
- Ensure the video path is correct and the file exists
- Use full paths if relative paths don't work
- Check file permissions

### Error: "No trained model found"
- Train a model first: `python train.py --config configs/default.yaml`
- Or ensure `checkpoints/best_model.pt` exists

### Error: "Could not extract pose/keypoints"
- Ensure video has clear full-body visibility
- Try increasing video resolution
- Ensure minimum lighting in the video
- Check that person is visible for most of the video

### Generated music sounds strange
- Try adjusting temperature (default is 1.0)
- Check that input video is clear and well-lit
- Ensure poses are properly detected (see pose extraction logs)

### Performance Issues
- Use `--device cpu` explicitly if GPU causes issues
- Process shorter videos (< 5 minutes) for faster generation
- Reduce model complexity if needed (modify config)

---

## Python API Usage

You can also use the generation functionality directly in Python:

```python
from src.inference import DanceToMusicInference, MusicPostprocessor
from pathlib import Path

# Initialize generator
generator = DanceToMusicInference(
    model_path="checkpoints/best_model.pt",
    config_path="configs/default.yaml",
    device="cpu"
)

# Generate from video
midi = generator.generate_from_video(
    video_path="dance.mp4",
    save_path="output.mid",
    temperature=1.0,
    top_k=40
)

# Apply post-processing
midi = MusicPostprocessor.apply_all(midi)
midi.write("output_postprocessed.mid")
```

---

## Tips for Better Results

### 1. Video Quality
- ✅ Clear, well-lit dancing
- ✅ Full body visible
- ✅ 30+ frames per second
- ❌ Dark or cluttered background
- ❌ Partial body visibility
- ❌ Very fast jerky motion

### 2. Dance Complexity
- Simple, rhythmic movements → More consistent music
- Complex varied movements → More diverse music
- Repetitive patterns → Music echoes patterns

### 3. Model Selection
- Use `best_model.pt` for general use
- Experiment with different epochs for different styles
- Earlier epochs (5-15) = more general
- Later epochs (40-50) = more specialized

### 4. Temperature Tuning
- Start with 1.0 (default)
- Adjust based on desired creativity
- Different videos may need different temperatures

---

## Output Customization

### Playing Generated MIDI:
```bash
# Using fluidsynth (if installed)
fluidsynth soundfont.sf2 output.mid

# Using other software
# - DAWs: Import the .mid file directly
# - Music players: Some support MIDI playback
# - Online tools: musicxml.com, etc.
```

### Converting MIDI to Audio:
```bash
# Using FluidSynth
fluidsynth -F output.wav soundfont.sf2 output.mid

# Using other tools
python midi_to_wav.py output.mid output.wav
```

---

## Advanced Options

### Batch Processing Multiple Videos:
Create a script to process video directory:

```python
from pathlib import Path
import subprocess

video_dir = Path("videos")
output_dir = Path("music")

for video in video_dir.glob("*.mp4"):
    output = output_dir / f"{video.stem}.mid"
    cmd = f"python generate_music_from_video.py {video} --output {output}"
    subprocess.run(cmd)
```

### Custom Settings per Video:
Store video-specific parameters in JSON and load them dynamically.

---

## Performance Notes

Typical processing times on CPU:
- **1 minute video**: 2-3 minutes to process
- **5 minute video**: 10-15 minutes to process
- **GPU (CUDA)**: ~2-3x faster

Processing includes:
1. Pose detection & feature extraction
2. Music generation with transformer
3. Post-processing

---

## Next Steps

- 📚 Study generated MIDI files and compare with input videos
- 🎯 Train additional models on more diverse dance styles
- 🔧 Fine-tune hyperparameters (temperature, top-k) for your needs
- 🎨 Experiment with post-processing for different sound aesthetics

---

## Support

For issues or questions:
1. Check the logs in `logs/` directory
2. Review error messages carefully
3. Verify video format and quality
4. Ensure model checkpoint exists
5. Check that all dependencies are installed

---

**Happy music generation! 🎵🎬**
