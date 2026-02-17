# Quick Workflow Diagram

## Summary (One Page)

```
┌─────────────────────────────────────────────────────────────────────┐
│                     DANCE-TO-MUSIC GENERATION                       │
└─────────────────────────────────────────────────────────────────────┘

INPUT: Dance Video (MP4)
   │
   ├──→ [Frame Extraction] 
   │    Extract all frames from video
   │    Output: 2,555 RGB images
   │
   ├──→ [Pose Detection] (MediaPipe)
   │    Find 33 body landmarks per frame
   │    Output: 2,555 × 33 × 3 (x, y, z coordinates)
   │
   ├──→ [Motion Features]
   │    Compute positions, velocities, energy
   │    Output: 2,555 × 199D vectors
   │
   ├──→ [Dance Encoder]
   │    MLP + Attention layers
   │    Compress motion info to condition
   │    Output: 2,555 × 128D condition vectors
   │
   ├──→ [Music Generator Transformer]
   │    Autoregressive generation
   │    Generate 1,024 music tokens
   │    Output: [0, 96, 61, 110, 45, ...] (1024 tokens)
   │
   ├──→ [Token Parsing]
   │    Convert tokens to MIDI events
   │    Output: [note_on, note_off, time_delta, ...]
   │
   ├──→ [MIDI Assembly]
   │    Build MIDI object from events
   │    Output: MIDI file with 219 notes
   │
   ├──→ [Audio Synthesis]
   │    Generate sine waves for each note
   │    Mix multiple simultaneous notes
   │    Output: 44,100 Hz WAV audio
   │
   └──→ [Playback]
        Play music via speaker
        Output: 🎵 SOUND 🎵
```

## Detailed Processing Stages

### Stage 1: Video → Dance Features
```
Video File
├─ Load frames (30 FPS)
├─ Detect 33 joints/frame
├─ Extract positions (99D)
├─ Compute velocities (99D)
├─ Calculate energy (1D)
└─ Result: (T, 199D) features
   where T = 2,555 frames
```

### Stage 2: Dance Features → Condition
```
Motion Features (2,555, 199)
├─ Frame-wise MLP: 199 → 256
├─ Multi-head attention: 256 → 256
├─ Projection: 256 → 128
└─ Result: (2,555, 128) condition
   "What is the dancer doing?"
```

### Stage 3: Condition → Music Tokens
```
Dance Condition (2,555, 128)
├─ Start with token [0]
├─ For each step (1 to 1024):
│  ├─ Forward pass through transformer
│  ├─ Get logits (scores) for each note
│  ├─ Apply temperature scaling
│  ├─ Top-k sampling: pick from top 100
│  └─ Sample next token
└─ Result: (1,024,) token sequence
   Each token is a MIDI pitch/velocity
```

### Stage 4: Tokens → MIDI
```
Token Sequence [0, 96, 61, 110, ...]
├─ Parse tokens:
│  ├─ 0-127: Pitch tokens
│  ├─ 128-255: Velocity tokens
│  └─ 240-254: Time delta tokens
├─ Convert to events
├─ Build MIDI object
└─ Result: MIDI file
   219 notes, 56.4 seconds
```

### Stage 5: MIDI → Audio
```
MIDI File
├─ For each of 219 notes:
│  ├─ frequency = 440 Hz × 2^((pitch-69)/12)
│  ├─ Generate sine wave
│  ├─ Apply envelope (attack, release)
│  ├─ Scale by velocity (amplitude)
│  └─ Add to audio mix
├─ Normalize (prevent clipping)
├─ Convert to 16-bit
└─ Result: WAV file
   4.7 MB, 56.4 seconds
```

---

## Architecture Components

```
┌────────────────────────────────────────────────┐
│         DANCE-TO-MUSIC MODEL (3.7M params)     │
├────────────────────────────────────────────────┤
│                                                │
│  INPUT: Dance Features (T, 199)               │
│    ↓                                           │
│  ┌──────────────────────────────────────────┐ │
│  │      DANCE ENCODER (650K params)         │ │
│  ├──────────────────────────────────────────┤ │
│  │  Frame MLP:       199 → 256              │ │
│  │  Attention:       256 → 256 (8 heads)    │ │
│  │  Projection:      256 → 128              │ │
│  │  OUTPUT: Condition (T, 128)              │ │
│  └──────────────────────────────────────────┘ │
│    ↓                                           │
│  ┌──────────────────────────────────────────┐ │
│  │  MUSIC TRANSFORMER (3M params)           │ │
│  ├──────────────────────────────────────────┤ │
│  │  Token Embedding:  256-D                 │ │
│  │  Transformer Decoder: 4 layers           │ │
│  │    - Self-Attention: 8 heads             │ │
│  │    - Cross-Attention: condition          │ │
│  │    - Feed-Forward: 512-D hidden          │ │
│  │  Output: Logits for next token (256,)    │ │
│  └──────────────────────────────────────────┘ │
│    ↓                                           │
│  SAMPLING (temperature, top-k)               │
│    ↓                                           │
│  OUTPUT: Music Tokens (1024,)                │
│                                                │
└────────────────────────────────────────────────┘
```

---

## Data Dimensions Through Pipeline

```
Layer                          Input Shape        Output Shape
─────────────────────────────────────────────────────────────
Video Input                    85 seconds         -
Frame Extraction               -                  (2555, 384, 384, 3)
Pose Detection                 (2555, 384, 384, 3) → (2555, 33, 3)
Motion Features                (2555, 33, 3)     → (2555, 199)
Frame MLP                      (2555, 199)       → (2555, 256)
Attention                      (2555, 256)       → (2555, 256)
Condition Projection           (2555, 256)       → (2555, 128)
Transformer (per token)        (step, 128)       → (vocab_size=256,)
Token Sampling                 (256,) logits     → scalar token
Token Sequence                 -                 → (1024,) tokens
Token Parsing                  (1024,)           → event list
MIDI Assembly                  event list        → MIDI object
Audio Synthesis                MIDI              → (samples,) float32
Audio Conversion              (samples,)         → (samples,) int16
WAV File                       samples           → 4.7 MB file
```

---

## Processing Time Breakdown

```
Operation                      Time        Notes
─────────────────────────────────────────────────────────
Load video                     5-10 sec    Depends on file size
Extract frames                 10-30 sec   Frame by frame reading
Pose detection                 30-60 sec   2,555 frames × 25ms each
Motion features                5-10 sec    Fast numpy operations
Dance encoding                 1-2 sec     Single forward pass
Music generation               30-120 sec  1,024 autoregressive steps
Token parsing                  <1 sec      Just parsing logic
MIDI assembly                  <1 sec      Building data structure
Audio synthesis                5-10 sec    Waveform generation
─────────────────────────────────────────────────────────
TOTAL                          ~2-4 min    Typical: 2-3 minutes
```

---

## Code Files & Responsibilities

```
generate.py
├─ Entry point for pipeline
└─ Orchestrates all operations

src/
├─ dance_extractor.py
│  ├─ extract_pose_sequence(): Video → 33 joints
│  └─ compute_motion_features(): Joints → 199D vectors
│
├─ music_generator.py
│  ├─ DanceConditionEncoder: 199 → 128 condition
│  ├─ MusicTransformer: Token generation
│  └─ DanceToMusicModel: Full pipeline
│
├─ music_encoder.py
│  ├─ MusicTokenizer: Tokens ↔ MIDI events
│  └─ MusicalAnalyzer: Feature extraction
│
├─ trainer.py
│  ├─ DanceMusicDataset: Train data loading
│  └─ Trainer: Training loop
│
└─ inference.py
   ├─ DanceToMusicInference: Full inference
   └─ MusicPostprocessor: Quality improvements

midi_player.py
├─ Audio synthesis
├─ MIDI playback
└─ Format conversion

listen.py
└─ Simple playback interface

configs/default.yaml
└─ All hyperparameters
```

---

## Key Parameters & Their Effects

```
Parameter           Value    Effect
────────────────────────────────────────────────────
temperature         1.2      Higher = more creative
top_k               100      Higher = more varied
fps                 30       Video frame rate
max_dance_length    2560     Max frames processed
max_music_length    1024     Max tokens generated
condition_dim       128      Compression of dance info
vocab_size          256      Total possible tokens
attention_heads     8        Parallel attention paths
transformer_layers  4        Model depth
```

---

## Example: Step-by-Step for 10 Seconds of Video

### Input
- Duration: 10 seconds
- Frame rate: 30 FPS
- Frames: 300
- Video file: 50-100 MB

### Processing
1. **Pose Detection**: 300 frames × 33 joints = 9,900 coordinates
2. **Motion Compression**: 300 frames × 199D = 59,700 numbers
3. **Dance Encoding**: 300 frames → condition vectors
4. **Token Generation**: ~300 tokens (one per frame roughly)
5. **MIDI Assembly**: ~50-80 notes created
6. **Audio**: ~10 seconds of music

### Output
- MIDI file: ~30 KB
- WAV file: ~900 KB
- Audio duration: 10 seconds

---

## Extending the Pipeline

### Add Different Motion Types
```python
# In src/dance_extractor.py
def compute_motion_features(pose_seq):
    # Add rotation features
    # Add hand motion separately
    # Add balance metrics
    # Returns: (T, increased_dim)
```

### Use Different Music Model
```python
# In src/music_generator.py
class DifferentTransformer(nn.Module):
    # Replace MusicTransformer
    # Different architecture
    # Different token scheme
```

### Improve Audio Quality
```python
# In midi_player.py
# Use FluidSynth with soundfonts
# Use MuseScore rendering
# Use more sophisticated synthesis
```

---

That's the complete workflow! Key takeaway:

**Video → Pose → Features → Condition → Tokens → MIDI → Audio → Music** 🎵
