# 🎵 Dance-to-Music Generation - Quick Start Guide

## What This Does

This system generates **musical MIDI files from dance videos**. 
- Upload a video of someone dancing
- The AI extracts their pose/movements
- A trained transformer model generates music that matches the dance
- You get a MIDI file you can play in any music software

---

## 🚀 Getting Started (3 Ways)

### 1️⃣ **FASTEST WAY** - Single Line
```bash
python quick_generate.py your_video.mp4
```
Done! Output will be `your_video_music.mid`

---

### 2️⃣ **EASY WAY** - With Control
```bash
python generate_music_from_video.py video.mp4 --temperature 1.0 --output my_music.mid
```

**Key Options:**
- `--temperature 0.8` → More repetitive/conservative
- `--temperature 1.5` → More creative/varied
- `--output file.mid` → Custom output name
- `--model checkpoints/epoch_30.pt` → Use different checkpoint

---

### 3️⃣ **BATCH MODE** - Multiple Videos
```bash
python batch_generate.py videos_folder/ output_folder/
```
Processes all MP4 files in a folder automatically.

---

## 📊 Check Available Models

```bash
python model_info.py
```

Shows all trained checkpoints and their sizes. **22 models available!**

---

## 🎬 Requirements for Video

Your dance video **must have:**
- ✅ Clear, well-lit dancing person
- ✅ Full body visible (or at least torso + limbs)
- ✅ 10+ seconds duration
- ✅ Standard video format (MP4, AVI, MOV, etc.)

**Video doesn't need:**
- ❌ Perfect video quality
- ❌ Professional lighting
- ❌ Just one person
- ❌ Specific dance style

---

## 🎛️ Temperature Explained

Controls how "creative" the music generation is:

```
0.5  → Very repetitive, predictable music
1.0  → Balanced (default, recommended)
1.5+ → Very creative, experimental
```

**Example:**
```bash
# Conservative - good for loops
python quick_generate.py dance.mp4 --temperature 0.5

# Creative - good for exploration  
python quick_generate.py dance.mp4 --temperature 1.5
```

---

## 📁 Output Files

Generated music saved as:
- **Format:** `.mid` (MIDI - works in all DAWs)
- **Location:** Same folder as input or specified with `--output`
- **Contents:** Multiple instrument tracks with notes and timings

### Open with:
- **DAWs:** FL Studio, Ableton, Logic Pro, Reaper, etc.
- **Online:** musicxml.com, flat.io, etc.
- **Convert to audio:** Use `batch_midi_to_wav.py`

---

## 💻 Command Reference

| Task | Command |
|:---|:---|
| Quick generation | `python quick_generate.py video.mp4` |
| With options | `python generate_music_from_video.py video.mp4 --temperature 1.2` |
| Batch process | `python batch_generate.py videos/ output/` |
| Show models | `python model_info.py` |
| Model details | `python model_info.py best_model.pt` |

---

## 🔧 Common Options

```bash
python generate_music_from_video.py video.mp4 \
  --temperature 1.0      # How creative (0.5-2.0)
  --top-k 40            # Vocabulary diversity (30-50)
  --output output.mid   # Where to save
  --model best_model.pt # Which checkpoint
  --no-postprocessing   # Skip cleanup
```

---

## ⚡ Performance

**Processing time (on CPU):**
- **30 seconds video:** ~1-2 minutes
- **1 minute video:** ~2-3 minutes
- **5 minutes video:** ~10-15 minutes

Consists of:
1. Pose detection from video (30%)
2. Feature extraction (20%)
3. Music generation (40%)
4. Post-processing (10%)

---

## 🎯 Pro Tips

### For Best Results:
1. **Good lighting** - Improves pose detection
2. **Full body visible** - More features to work with
3. **Distinct movements** - More expressive music
4. **Experiment with temperature** - Different videos need different settings
5. **Try different checkpoints** - `epoch_30.pt` vs `epoch_50.pt`

### If Music Sounds Off:
1. Try adjusting temperature (default is 1.0)
2. Check video is well-lit and clear
3. Ensure person is visible for most of video
4. Try a different epoch checkpoint
5. Enable/disable post-processing

---

## 📈 Available Models

| Model | Type | When to Use |
|:---|:---|:---|
| **best_model.pt** | General | 👈 Start here |
| **epoch_5-15.pt** | Early | More general/diverse |
| **epoch_25-35.pt** | Middle | Balanced |
| **epoch_45-50.pt** | Final | Most trained/specialized |

---

## 🐛 Troubleshooting

**"Video file not found"**
- Check path is correct
- Use full path if having issues
- File must exist and be readable

**"No trained model found"**
- Run `python model_info.py` to verify models exist
- Train a model first if needed: `python train.py`

**"Could not extract pose"**
- Ensure video is well-lit
- Person must be clearly visible
- Try different video

**"PyTorch not found"**
- Activate virtual environment: `.venv\Scripts\activate`
- Install: `pip install torch`

---

## 💡 Use Cases

### 🎓 Music Generation
- Generate background music for dance videos
- Create accompaniment for choreography
- Explore creative music compositions

### 🎬 Video Production
- Auto-compose scores to match dance moves
- Synchronize music to choreography
- Create adaptive soundtracks

### 🔬 Research
- Study dance-to-music relationship
- Analyze generated patterns
- Train improved models

### 🎮 Games & Apps
- Generate dynamic dance soundtracks
- Create adaptive music systems
- Use as music generation component

---

## 🎓 Next Steps

1. **Try it once:**
   ```bash
   python quick_generate.py sample_video.mp4
   ```

2. **Explore different settings:**
   ```bash
   python generate_music_from_video.py video.mp4 --temperature 0.8
   python generate_music_from_video.py video.mp4 --temperature 1.5
   ```

3. **Compare checkpoints:**
   ```bash
   python generate_music_from_video.py video.mp4 --model checkpoints/epoch_30.pt
   python generate_music_from_video.py video.mp4 --model checkpoints/epoch_50.pt
   ```

4. **Batch process videos:**
   ```bash
   python batch_generate.py my_videos/ output_music/
   ```

---

## 📚 Full Documentation

For detailed documentation, see [MUSIC_GENERATION_USAGE.md](MUSIC_GENERATION_USAGE.md)

---

## ✅ Summary

| Step | Command |
|:---|:---|
| **1. Check models** | `python model_info.py` |
| **2. Generate from video** | `python quick_generate.py video.mp4` |
| **3. Fine-tune settings** | `python generate_music_from_video.py video.mp4 --temperature 1.2` |
| **4. Batch process** | `python batch_generate.py videos/ output/` |
| **5. Open in DAW** | Double-click `.mid` file or drag to DAW |

---

## 🤝 Need Help?

1. Check logs in `logs/` folder
2. Read error message carefully
3. Review MUSIC_GENERATION_USAGE.md
4. Check video quality and format
5. Try different temperature setting

---

**That's it! Happy music generation! 🎵🎬**

For questions: Check the detailed guide in MUSIC_GENERATION_USAGE.md
