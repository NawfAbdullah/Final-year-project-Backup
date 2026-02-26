# 🎵 Dance-to-Music Generation Scripts - Complete Index

This document lists all available scripts for generating music from dance videos.

---

## 🚀 Generation Scripts (MAIN)

### 1. **quick_generate.py** ⭐ FASTEST
**The easiest way to get started**

```bash
python quick_generate.py video.mp4
python quick_generate.py video.mp4 output.mid
```

**What it does:**
- Takes one video as input
- Automatically loads best model
- Generates and post-processes music
- Saves output MIDI

**Best for:** Quick one-off generation, getting started

**No options** - keeps it simple!

---

### 2. **generate_music_from_video.py** 🎛️ ADVANCED
**Full-featured generation with fine control**

```bash
python generate_music_from_video.py video.mp4 \
  --output music.mid \
  --temperature 1.0 \
  --top-k 40 \
  --model checkpoints/best_model.pt
```

**Command-line options:**
- `--output` - Output file location
- `--model` - Which checkpoint to use
- `--temperature` - Creativity level (0.5-2.0)
- `--top-k` - Vocabulary diversity
- `--no-postprocessing` - Skip cleanup step
- `--save-frames` - Extract video frames
- `--frames-dir` - Where to save frames

**Best for:** Fine-tuning results, experiments, researchers

**Features:**
- Detailed logging
- Processbar with timing
- Full statistics in output
- Optional post-processing

---

### 3. **batch_generate.py** 📂 BATCH
**Process multiple videos at once**

```bash
python batch_generate.py videos_input/ videos_output/
python batch_generate.py videos/ music/ --temperature 1.2
```

**Command-line options:**
- `--pattern` - File pattern (default: *.mp4)
- `--model` - Which checkpoint
- `--temperature` - Creativity level
- `--top-k` - Vocabulary diversity
- `--no-postprocessing` - Skip cleanup
- `--skip-existing` - Don't reprocess

**Best for:** Processing 10+ videos, automation, batch jobs

**Features:**
- Progress bar
- JSON results summary
- Error handling per video
- Continue on errors
- Generate statistics

---

## 🔍 Utility Scripts

### 4. **model_info.py** 📊 INSPECT
**Check available trained models**

```bash
python model_info.py                          # List all
python model_info.py best_model.pt           # Details of one
python model_info.py checkpoints/epoch_30.pt # Specific checkpoint
```

**What it shows:**
- List of all checkpoints
- File sizes
- Last modified time
- Epoch and loss information
- Parameter counts
- Best model recommendation

**Best for:** Understanding what checkpoints you have

---

## 📚 Documentation Files

### QUICK_START_GENERATION.md
**→ START HERE IF NEW!**
- Quick examples (3 ways to use)
- Basic video requirements
- Common options explained
- Quick troubleshooting
- FAQs
- 5-minute read

### MUSIC_GENERATION_USAGE.md
**Comprehensive full documentation**
- All options explained
- All examples
- API usage
- Batch processing guide
- Advanced topics
- Troubleshooting section
- Performance notes
- Full reference

---

## 🎯 Quick Reference: Which Script to Use

| Use Case | Script | Command |
|:---|:---|:---|
| **First time** | quick_generate.py | `python quick_generate.py video.mp4` |
| **Fine-tune settings** | generate_music_from_video.py | `python generate_music_from_video.py video.mp4 --temperature 1.2` |
| **Multiple videos** | batch_generate.py | `python batch_generate.py videos/ output/` |
| **Check models** | model_info.py | `python model_info.py` |
| **Learn more** | Read docs | QUICK_START_GENERATION.md |

---

## 🔄 Data Flow

```
Dance Video Input
       ↓
[Dance Feature Extraction]
       ↓
Pose Detection (MediaPipe)
       ↓
Motion Features (T, 199)
       ↓
[Music Generation]
       ↓
Transformer Model (Trained)
       ↓
Music Tokens
       ↓
[Tokenizer]
       ↓
Pretty MIDI Object
       ↓
[Post-processing] (Optional)
       ↓
Output MIDI (.mid)
       ↓
Music File Ready!
```

---

## 🎬 Typical Workflow

### For Single Video:
```bash
# 1. Quick test
python quick_generate.py my_video.mp4

# 2. Check output
# (Open my_video_music.mid in your DAW)

# 3. Fine-tune if needed
python generate_music_from_video.py my_video.mp4 --temperature 1.2

# 4. Try different checkpoint
python generate_music_from_video.py my_video.mp4 --model checkpoints/epoch_30.pt
```

### For Multiple Videos:
```bash
# 1. Put videos in folder
mkdir videos
# (put video files here)

# 2. Batch process
python batch_generate.py videos/ output_music/

# 3. Check results
cat output_music/batch_results.json

# 4. Open generated MIDI files
# (in your DAW)
```

### For Research/Fine-tuning:
```bash
# 1. Check available models
python model_info.py

# 2. Try different settings
python generate_music_from_video.py video.mp4 --temperature 0.5 --model checkpoints/epoch_10.pt
python generate_music_from_video.py video.mp4 --temperature 1.0 --model checkpoints/epoch_30.pt
python generate_music_from_video.py video.mp4 --temperature 1.5 --model checkpoints/epoch_50.pt

# 3. Compare results and pick best
```

---

## ⚙️ Configuration

All scripts use config from:
```
configs/default.yaml
```

Modify this to change:
- Model architecture
- Feature dimensions
- Vocabulary size
- Default parameters
- etc.

---

## 📊 Checkpoints Available

```
22 trained models available:

• best_model.pt (Latest best) ⭐
• epoch_005.pt through epoch_050.pt
• Multiple versions from training history
```

See `python model_info.py` for full list.

---

## 🐍 Python Usage

Can use scripts in Python directly:

```python
from src.inference import DanceToMusicInference, MusicPostprocessor

# Load model
gen = DanceToMusicInference("checkpoints/best_model.pt", "configs/default.yaml")

# Generate from video
midi = gen.generate_from_video("dance.mp4", "output.mid", temperature=1.0)

# Post-process
midi = MusicPostprocessor.apply_all(midi)
midi.write("output_final.mid")
```

---

## 📈 Parameters Explained

### Temperature
- **0.3-0.7:** Conservative, repetitive
- **0.8-1.2:** Balanced (RECOMMENDED)
- **1.3-2.0:** Creative, experimental

### Top-K
- **20-30:** Restrictive vocabulary
- **30-50:** Balanced (RECOMMENDED)
- **50+:** Large vocabulary

### Model Selection
- **best_model.pt:** General use (START HERE)
- **epoch_5-10.pt:** Very general, diverse
- **epoch_30.pt:** Balanced, reliable
- **epoch_50.pt:** Most trained, specialized

---

## 🎯 Common Tasks

### Task: Generate music for one video
```bash
python quick_generate.py video.mp4
```

### Task: Try different temperatures
```bash
for temp in 0.8 1.0 1.2 1.5; do
  python quick_generate.py video.mp4 --output "temp_${temp}.mid" --temperature $temp
done
```

### Task: Use all checkpoints
```bash
for epoch in 5 10 15 20 25 30 35 40 45 50; do
  python quick_generate.py video.mp4 --output "epoch_${epoch}.mid" --model "checkpoints/epoch_$epoch.pt"
done
```

### Task: Batch with specific settings
```bash
python batch_generate.py videos/ output/ \
  --temperature 1.2 \
  --model checkpoints/epoch_30.pt \
  --skip-existing
```

---

## ✅ Checklist

Before running:
- ✅ Video file exists
- ✅ Video is readable (clear, well-lit)
- ✅ Model checkpoint exists (`python model_info.py`)
- ✅ Config file exists (configs/default.yaml)
- ✅ PyTorch installed
- ✅ Dependencies installed

---

## 📝 Logs

All runs create logs in:
```
logs/generation_YYYYMMDD_HHMMSS.log
```

Batch runs also create:
```
output_music/batch_results.json
```

---

## 🚨 Common Issues

| Issue | Solution |
|:---|:---|
| Model not found | Run `python model_info.py` |
| Video not found | Check path exists |
| Pose not detected | Ensure video is clear and well-lit |
| Out of memory | Use `--device cpu` explicitly |
| Music sounds bad | Try different temperature |

---

## 📞 Support Resources

1. **Quick Questions:** See QUICK_START_GENERATION.md
2. **Detailed Help:** See MUSIC_GENERATION_USAGE.md
3. **Script Options:** Run with `--help`
   ```bash
   python quick_generate.py --help
   python generate_music_from_video.py --help
   python batch_generate.py --help
   ```
4. **Check Logs:** Look in logs/ folder

---

## 🎓 Learning Path

### Beginner
1. Read QUICK_START_GENERATION.md (5 min)
2. Run `python quick_generate.py sample.mp4` (2 min)
3. Open output in DAW (1 min)

### Intermediate
1. Read MUSIC_GENERATION_USAGE.md (15 min)
2. Try different temperatures (5 min)
3. Try different checkpoints (5 min)

### Advanced
1. Batch process multiple videos
2. Experiment with config parameters
3. Integrate in your own pipeline
4. See Python API usage in docs

---

## 🎬 Example Session

```bash
# 1. Check what models we have
python model_info.py

# 2. Quick generation
python quick_generate.py dance.mp4

# 3. Advanced generation with options
python generate_music_from_video.py dance.mp4 \
  --temperature 1.2 \
  --output creative_music.mid

# 4. Try different epoch
python generate_music_from_video.py dance.mp4 \
  --model checkpoints/epoch_30.pt \
  --output epoch30_music.mid

# 5. Batch process a folder
python batch_generate.py videos/ music_output/

# 6. Check results
cat music_output/batch_results.json
```

---

## 🎯 Summary

**3 main scripts:**
1. `quick_generate.py` - Easiest
2. `generate_music_from_video.py` - Full features
3. `batch_generate.py` - Multiple videos

**2 docs to read:**
1. QUICK_START_GENERATION.md - Quick overview
2. MUSIC_GENERATION_USAGE.md - Full reference

**Always available:**
- `model_info.py` - Check what models you have
- `--help` on any script for options

**Start with:** `python quick_generate.py video.mp4`

---

**Happy generating! 🎵**
