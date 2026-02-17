# Complete Workflow: Dance-to-Music Generation

## High-Level Overview

```
DANCE VIDEO
    ↓
Extract Pose Keypoints (33 joints × 3 axes)
    ↓
Compute Motion Features (199D: positions + velocities + energy)
    ↓
Encode Dance Condition (compact representation)
    ↓
Generate Music Tokens (1024 discrete tokens)
    ↓
Convert Tokens → MIDI Events
    ↓
Create MIDI File
    ↓
Synthesize Audio (WAV file)
    ↓
FINAL MUSIC OUTPUT
```

---

## Detailed Step-by-Step Workflow

### Phase 1: Video Analysis & Dance Feature Extraction

#### Input: Dance Video File
- MP4, AVI, or other video format
- Any resolution, any frame rate
- Example: `E:\gMH_sFM_c05_d24_mMH1_ch16.mp4` (2,555 frames)

#### Step 1a: Video Loading & Frame Extraction
```python
# Code: src/dance_extractor.py → extract_pose_sequence()

Video (e.g., 30 fps, 85 seconds) 
  ↓ Read into frames
Frame array: [Frame_0, Frame_1, Frame_2, ..., Frame_2554]
  ↓ Each frame is H×W×3 (RGB image)
  ↓ Resize to 384×384 for consistency
```

**Output**: Video frame sequence ready for pose detection

#### Step 1b: Pose Detection with MediaPipe
```python
# Code: src/dance_extractor.py → extract_pose_sequence()

For each frame:
  1. Run MediaPipe Pose detection
  2. Extract 33 body landmarks (joints):
     - Head, shoulders, elbows, wrists (10 upper body)
     - Spine, hips, knees, ankles (10 lower body)
     - 13 other keypoints
  3. Each landmark: (x, y, z, confidence)
  
Result: Pose sequence of shape (T, 33, 3)
  - T = number of frames (e.g., 2555)
  - 33 = body joints
  - 3 = x, y, z coordinates
```

**Output**: Raw motion capture data

#### Step 1c: Motion Feature Computation
```python
# Code: src/dance_extractor.py → compute_motion_features()

From pose sequence (T, 33, 3):
  
  1. Extract Positions (99D)
     - Flatten 33 joints × 3 coordinates
     - normalize to [0, 1] range
  
  2. Compute Velocities (99D)
     - Frame-to-frame position changes
     - Δ_t = position_t - position_{t-1}
  
  3. Calculate Energy (1D)
     - L2 norm of all velocities
     - Measures overall motion intensity
  
  4. Smooth Features
     - Apply temporal smoothing (Gaussian filter)
     - Remove noise and jitter

Final dance features: (T, 199)
  - T = 2555 frames
  - 199 = 99 positions + 99 velocities + 1 energy
```

**Output**: Motion feature matrix (2555, 199)

---

### Phase 2: Dance Encoding

#### Step 2a: Temporal Feature Encoding
```python
# Code: src/music_generator.py → DanceConditionEncoder

Input: Dance features (T, 199)

For each time step t:
  1. MLP layer: 199 → 256 dimensions
     - Compresses and enriches features
  
  2. Output: (T, 256) = Encoded frames

Example:
  Frame 0: [v1, v2, ..., v199] → MLP → [e1, e2, ..., e256]
  Frame 1: [v1, v2, ..., v199] → MLP → [e1, e2, ..., e256]
  ...
```

**Output**: Temporally encoded features (2555, 256)

#### Step 2b: Temporal Aggregation with Attention
```python
# Code: src/music_generator.py → DanceConditionEncoder

Input: Encoded features (T, 256)

Multi-head Self-Attention (number of heads = 8):
  - Each position attends to all other positions
  - Learns temporal dependencies and patterns
  - Compresses sequence information
  
Output from attention: (T, 256)
  - Still same size but enriched with context
```

**Output**: Attention-enriched features (2555, 256)

#### Step 2c: Condition Projection
```python
# Code: src/music_generator.py → DanceConditionEncoder

Input: Attention-enriched features (T, 256)

Linear projection: 256 → 128 dimensions
  - Creates final condition vectors
  
Output: (T, 128)
  - Each time step has a 128D condition vector
  - Encodes "what is the dancer doing right now?"
```

**Output**: Dance condition matrix (2555, 128)
This becomes the "prompt" that guides music generation!

---

### Phase 3: Music Token Generation

#### Step 3a: Initialize Generation
```python
# Code: src/music_generator.py → MusicTransformer.generate()

Setup:
  - Start with token 0 (empty/silence)
  - Max length: 1024 tokens to generate
  - Temperature: 1.2 (controls randomness)
  - Top-k: 100 (vocabulary filtering)
  
generated_tokens = [0, ?, ?, ?, ... ] (length 1024)
                   ↑ only this is known
```

#### Step 3b: Autoregressive Generation Loop
```python
# Code: src/music_generator.py → MusicTransformer.generate()

For step = 1 to 1024:
  
  1. Forward pass through Music Transformer
     Input: generated_tokens[0:step] + condition
     Output: logits for next token
     Size: (vocab_size=256,)
  
  2. Apply temperature scaling
     logits = logits / temperature (1.2)
     → Higher temperature = more random choices
  
  3. Top-k filtering
     Keep only top 100 logits (vocabulary size)
     Set others to -∞
     → Reduces noise in generation
  
  4. Convert logits to probabilities
     probs = softmax(logits)
     Σ probs = 1.0
  
  5. Sample next token
     next_token ~ multinomial(probs)
     generated_tokens[step] = next_token
  
  6. Stop if EOS (end of sequence) token encountered

Result: Full token sequence [0, t1, t2, ..., t1023]
```

**Output**: Generated token sequence (1024 tokens)

Example token sequence (first 50 tokens shown):
```
[0, 0, 96, 0, 61, 110, 45, 0, 39, 17, 3, 0, 9, 0, 0, 0, 25, 54, 13, 64,
 47, 36, 61, 0, 0, 80, 0, 127, 0, 0, 71, 0, 48, 0, 0, 65, 77, 0, 0, 59,
 58, 0, 62, 0, 44, 0, 89, 0, 51, 91]
```

---

### Phase 4: Token-to-MIDI Conversion

#### Step 4a: Parse Token Sequence
```python
# Code: src/music_encoder.py → _tokens_to_events()

Input: Token sequence [0, 0, 96, 0, 61, 110, ...]

Tokenizer ranges:
  Pitch tokens:    0-127      (note pitches)
  Velocity tokens: 128-255    (note dynamics)
  Time tokens:     240-254    (timing information)
  Pad token:       254        (padding)
  EOS token:       255        (end of sequence)

Parse tokens into events:
  Token 0   → Pitch C (middle C, MIDI note 0)
  Token 0   → Pitch C again (default velocity if no velocity token)
  Token 96  → Pitch (96 semitones above C)
  Token 0   → Pitch C
  Token 61  → Pitch (61 semitones)
  ...

Result: List of events
  [
    {'type': 'note_on', 'pitch': 0, 'velocity': 64},
    {'type': 'note_on', 'pitch': 96, 'velocity': 64},
    {'type': 'time', 'value': 250},  # 250ms duration
    {'type': 'note_off', 'pitch': 0},
    ...
  ]
```

**Output**: Sequence of MIDI events

#### Step 4b: Construct MIDI Object
```python
# Code: src/music_encoder.py → _events_to_midi()

Input: MIDI events

Build MIDI step by step:
  1. Create new MIDI object with tempo=120 BPM
  2. Create Piano instrument (program 0)
  3. Process events in order:
     
     Event 1: note_on(0, 64)
       → Store: start_time=0, pitch=0, velocity=64
     
     Event 2: note_on(96, 64)  
       → Store: start_time=0.25s, pitch=96, velocity=64
     
     Event 3: time(250ms)
       → Advance current_time to 0.5s
     
     Event 4: note_off(0)
       → Create: Note(pitch=0, start=0, end=0.25, velocity=64)
       → Add to MIDI instrument

Result: MIDI object with Note collection
  Notes:
    Note 1: pitch=0, start=0.0s, end=0.25s, velocity=64
    Note 2: pitch=96, start=0.25s, end=0.5s, velocity=64
    Note 3: pitch=61, start=0.5s, end=0.75s, velocity=64
    ...
```

**Output**: PrettyMIDI object with musical notes

#### Step 4c: Save MIDI File
```python
# Code: generate.py

midi.write('output_music.mid')

File format: Standard MIDI (.mid)
  - Contains: Note events, timing, tempo
  - Size: ~60 bytes for 1 note, scales with complexity
  - Playable by: Any MIDI player, DAW, music app
```

**Output**: `output_music.mid` file

---

### Phase 5: Audio Synthesis

#### Step 5a: Convert MIDI to Audio Format
```python
# Code: midi_player.py → MIDIAudioConverter.midi_to_audio_synthetic()

Input: MIDI file with 219 notes, 56.4 seconds duration

For each note in MIDI:
  1. Calculate frequency
     frequency_hz = 440 * 2^((pitch - 69) / 12)
     Example: pitch 69 → 440 Hz (A4, standard tuning)
             pitch 70 → ~466 Hz (A#4)
  
  2. Generate sine wave
     For duration of note (e.g., 0.25 seconds):
       waveform = sin(2π × frequency × t)
       Sample at 44,100 Hz (CD quality)
       219 notes × duration = ~56 second audio
  
  3. Apply amplitude envelope
     Velocity (1-127) → Loudness (0-1)
     Attack: 0-10ms fade in
     Release: 90-100ms fade out
     → Makes notes sound natural, not robotic
  
  4. Mix all notes together
     If multiple notes at same time:
       output(t) = sin(freq1*t) + sin(freq2*t) + ...
     → Creates polyphonic (multi-voice) music

Result: Raw audio samples as float32 array
  Shape: (44,100 × 56.4) = ~2.48 million samples
```

**Output**: Raw audio waveform

#### Step 5b: Normalize and Convert to 16-bit
```python
max_sample = max(|audio|)
normalized = audio / max_sample * 0.95
  → Prevents clipping (distortion)
  → Brings to -1.0 to +1.0 range

Convert to 16-bit integer:
  audio_int16 = normalized × 32767
  Range: -32,768 to +32,767
  → Standard audio format for WAV files
```

**Output**: 16-bit audio samples

#### Step 5c: Write WAV File
```python
# Code: midi_player.py (Python wave module)

Create WAV file with:
  - 1 channel (mono)
  - 16-bit depth
  - 44,100 Hz sample rate
  - ~56 seconds duration
  - File size: ~4.7 MB

WAV = Waveform Audio File Format
  - Uncompressed audio
  - Highest quality
  - Universally compatible
```

**Output**: `music_output.wav` file

---

### Phase 6: Playback

#### Option A: Direct MIDI Playback
```bash
python listen.py output_music.mid

Flow:
  1. Try Windows Media Player
  2. Try VLC (if installed)
  3. Use system default MIDI player
  4. If none available → auto-convert to WAV
```

#### Option B: WAV Audio Playback
```bash
# Automatic via listen.py
# Or manual with any media player
# Can open: Windows Media Player, VLC, Audacity, etc.
```

---

## Complete Pipeline

```
Video File (MP4)
    ↓
[Video Loader]
    ↓ Extracts frames
Frame Sequence (T, H, W, 3)
    ↓
[MediaPipe Pose Detector]
    ↓ 33 joints per frame
Pose Sequence (T, 33, 3)
    ↓
[Motion Feature Extractor]
    ↓ pos + vel + energy
Dance Features (T, 199D)
    ↓
[Dance Encoder - Frame MLP]
    ↓ 199D → 256D
Encoded Features (T, 256D)
    ↓
[Dance Encoder - Attention]
    ↓ temporal aggregation
Enriched Features (T, 256D)
    ↓
[Dance Encoder - Projection]
    ↓ 256D → 128D condition
Dance Condition (T, 128D)    ←─────────────┐
    ↓                                       │
[Music Transformer Generator]               │
    ↓ Uses condition to guide generation   │
Music Tokens (1024,)                        │
    ↓                                       │
[Token Parser]                              │
    ↓ tokens → events                       │
MIDI Events (list of dicts)                 │
    ↓                                       │
[MIDI Constructor]                          │
    ↓ events → notes                        │
MIDI Object with Notes          ← condition used here
    ↓                                       │
[MIDI Writer]                               │
    ↓                                       │
MIDI File (output_music.mid)                │
    ↓                                       │
[Audio Synthesizer]                         │
    ↓ notes → waveforms                     │
Raw Audio (PCM float32)
    ↓
[Audio Normalizer]
    ↓
Normalized Audio (float32)
    ↓
[Bit Converter]
    ↓ float → int16
Audio Samples (int16)
    ↓
[WAV Writer]
    ↓
WAV File (music_output.wav)
    ↓
[Player / Listener]
    ↓
🎵 MUSIC OUTPUT 🎵
```

---

## Key Statistics for Example

```
Input Video:
  Duration: 85 seconds
  Frames: 2,555
  Frame rate: 30 FPS

Dance Features:
  Pose: 33 joints × 2,555 frames
  Motion: 199 dimensions × 2,555 frames
  Memory: ~2 MB

Model Processing:
  Dance encoder params: ~650K
  Music transformer params: ~3M
  Total: ~3.7M parameters

Generated Music:
  Tokens: 1,024
  Notes: 219
  Duration: 56.4 seconds
  Unique pitches: 60
  Pitch range: C0 to B9 (full piano)

Audio Output:
  Format: WAV, 44.1 kHz, 16-bit, mono
  Sample count: ~2.48 million
  File size: 4.7 MB
  Duration: 56.4 seconds
```

---

## Step-by-Step Command Walkthrough

### Step 1: Generate Music
```bash
python generate.py E:\dance_video.mp4 --output my_music.mid
```

What happens:
1. Load video with OpenCV
2. Extract 2,555 frames
3. Run MediaPipe on each frame (2,555 detections)
4. Compute motion features (2,555 × 199)
5. Encode dance condition via encoder
6. Generate 1,024 music tokens using transformer
7. Convert tokens to MIDI events
8. Write MIDI file to disk

Duration: ~2 minutes for typical video

### Step 2: Listen to MIDI
```bash
python listen.py my_music.mid
```

What happens:
1. Check for installed MIDI players
2. Open with best available player
3. OR auto-convert to WAV if needed

### Step 3: Export to Audio
```bash
python midi_player.py my_music.mid --convert --output song.wav
```

What happens:
1. Load MIDI file
2. Parse all 219 notes
3. Generate sine waves for each
4. Mix frequencies (polyphony)
5. Apply envelopes (attack/release)
6. Normalize audio
7. Convert to 16-bit
8. Write WAV file (4.7 MB)

Duration: ~5-10 seconds

---

## Data Flow Summary

| Stage | Input | Process | Output |
|-------|-------|---------|--------|
| 1 | MP4 video | Frame extraction | RGB frames |
| 2 | RGB frames | MediaPipe | 33 pose joints |
| 3 | Pose data | Feature computation | 199D vectors |
| 4 | Motion features | Attention encoding | 128D conditions |
| 5 | Dance condition | Transformer | 1024 tokens |
| 6 | Tokens | Event parsing | MIDI events |
| 7 | Events | MIDI building | MIDI file |
| 8 | MIDI | Synthesis | WAV audio |
| 9 | WAV | Playback | 🎵 Sound |

---

## Configuration

All parameters defined in `configs/default.yaml`:

```yaml
# Input/output
fps: 30                  # Video frame rate
max_dance_length: 2560   # Max frames to process
max_music_length: 1024   # Max tokens to generate

# Model architecture
dance_feature_dim: 199   # Pose + velocity + energy
condition_dim: 128       # Dance condition size
embedding_dim: 256       # Token embedding size
vocab_size: 256          # Music token vocabulary

# Training (if you train)
batch_size: 8
learning_rate: 0.001
num_epochs: 50

# Generation
default_tempo: 120       # BPM
temperature: 1.2         # Randomness
top_k: 100               # Vocabulary filtering
```

---

## Common Modifications

### Make music faster
```bash
python generate.py video.mp4 --temperature 0.8 --top-k 50
# Generates more predictable, tighter sequences
```

### Make music more creative
```bash
python generate.py video.mp4 --temperature 1.5 --top-k 150
# More diverse, surprising note choices
```

### Adjust audio quality
```bash
# Higher sample rate = better quality but larger file
python midi_player.py output_music.mid --convert --sample-rate 48000
```

### Custom output locations
```bash
python generate.py video.mp4 \
  --output /path/to/my_music.mid \
  --export-audio /path/to/my_music.wav \
  --listen
```

---

That's the complete workflow! Let me know if you'd like me to explain any specific part in more detail.
