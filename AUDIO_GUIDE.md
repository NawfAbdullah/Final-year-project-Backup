# Audio Playback & MIDI Conversion Guide

## Overview

After generating music with the dance-to-music model, you can listen to and export the generated MIDI files to audio formats.

## Quick Start

### Listen to Generated Music

```bash
# The simplest way - automatically plays output_music.mid
python listen.py

# Or specify a MIDI file
python listen.py output_music.mid
```

### Convert MIDI to WAV Audio

```bash
# Convert to WAV using high-quality synthesis
python midi_player.py output_music.mid --convert --output music.wav

# Specify duration (stretches notes if MIDI is short)
python midi_player.py output_music.mid --convert --output music.wav

# Test the conversion
python midi_player.py output_music.mid --convert --output test_music.wav --method synthetic
```

## Features

### Playback Methods

The system tries multiple playback methods in order:

1. **Windows Media Player** (automatic)
   - Uses Windows default MIDI player
   - Works if a MIDI player is associated with .mid files

2. **VLC Media Player**
   - If installed: `C:\Program Files\VideoLAN\VLC\vlc.exe`
   - Provides reliable MIDI playback

3. **System Default Media Player**
   - Falls back to OS default

### Audio Conversion

If no MIDI player is available, automatically convert to WAV audio:

#### Synthetic Synthesis (⭐ Recommended - Fastest)

Uses sine-wave synthesis to create playable audio:
- **Pros**: Fast, works immediately, no dependencies
- **Cons**: Basic sound quality (no instrument samples)
- **Best for**: Quick listening, testing

```bash
python midi_player.py your_file.mid --convert --output audio.wav --method synthetic
```

#### FluidSynth (Best Quality)

Uses soundfont files for realistic instrument sounds:
- **Pros**: High quality, realistic sounds
- **Cons**: Requires FluidSynth installation + soundfont files

Install FluidSynth:
- Windows: Download from https://www.fluidsynth.org/download/
- Then run: `fluidsynth -ni soundfont.sf2 input.mid -F output.wav`

#### Music21 + MuseScore

Uses MuseScore for professional rendering:
- **Pros**: Very high quality
- **Cons**: Requires MuseScore installation (large download)

Install MuseScore: https://musescore.org/download

### Audio Quality

| Method | Quality | Speed | Dependencies |
|--------|---------|-------|--------------|
| Synthetic | Basic | Fast ⚡ | None |
| FluidSynth | Good | Fast ⚡ | FluidSynth |
| Music21 | Excellent | Slow 🐢 | MuseScore |

## Usage Examples

### Generate and Listen to Music

```bash
# Step 1: Generate music from dance video
python generate.py dance_video.mp4 --output my_music.mid

# Step 2: Listen to it
python listen.py my_music.mid

# Or directly convert to audio
python midi_player.py my_music.mid --convert --output my_music.wav
```

### Batch Processing

```bash
# Convert all MIDI files in current directory to audio
for MIDI_FILE in *.mid; do
    python midi_player.py "$MIDI_FILE" --convert --output "${MIDI_FILE%.mid}.wav"
done
```

## Understanding Audio Output

### File Format
- **Format**: WAV (Waveform Audio File)
- **Channels**: Mono
- **Sample Rate**: 44,100 Hz (CD quality)
- **Depth**: 16-bit PCM
- **Typical Size**: ~400KB per 5 seconds of audio

### Playback Options

Once you have a WAV file:

1. **Windows Media Player**
   ```bash
   # Double-click the .wav file or:
   python -c "import os; os.startfile('music.wav')"
   ```

2. **Command Line Playback** (Windows)
   ```powershell
   powershell -c "Add-Type -AssemblyName System.Media; (New-Object Media.SoundPlayer 'music.wav').PlaySync()"
   ```

3. **Python Playback**
   ```python
   import wave
   import pyaudio
   
   with wave.open('music.wav', 'rb') as wav_file:
       # Read and play
       pass
   ```

4. **Online Tools**
   - Upload to: https://www.dropbox.com or Google Drive
   - Listen using any online player

## Troubleshooting

### "MIDI file has no notes"
- The tokenizer may have generated only silence
- Try: `python midi_player.py output_music.mid --convert`
- The synthetic converter will extend the duration automatically

### Audio is too short
- Generated MIDI is only 0.1 seconds
- The synthetic converter automatically stretches it to 5 seconds
- Adjust with: `--method synthetic`

###  "FluidSynth not found" warning
- FluidSynth is optional
- The system falls back to synthetic synthesis automatically
- To use FluidSynth, install from https://www.fluidsynth.org/

### Player doesn't recognize MIDI
- Install VLC: https://www.videolan.org/vlc/
- Or manually convert to WAV: `python midi_player.py file.mid --convert`

## Advanced Usage

### Custom Audio Parameters

```python
from midi_player import MIDIAudioConverter

converter = MIDIAudioConverter()

# High-quality synthesis
converter.midi_to_audio_synthetic(
    'input.mid',
    'output.wav',
    sample_rate=48000,  # Higher sample rate
    min_duration=10.0   # Stretch to 10 seconds
)
```

### Check MIDI Properties

```python
import pretty_midi

midi = pretty_midi.PrettyMIDI('output_music.mid')
print(f"Duration: {midi.get_end_time():.2f}s")
print(f"Instruments: {len(midi.instruments)}")
print(f"Total notes: {sum(len(i.notes) for i in midi.instruments)}")

for instrument in midi.instruments:
    print(f"  {instrument.name}: {len(instrument.notes)} notes")
```

## File Locations

After generation and conversion:
- `output_music.mid` - Generated MIDI file
- `output_music.wav` - Converted audio file (created on demand)
- `music_output.wav` - Alternative output name

All files are saved in the current directory (`c:\Users\knawf\finalyear\`).

## Next Steps

1. **Generate music**: `python generate.py video.mp4`
2. **Listen**: `python listen.py output_music.mid`
3. **Export**: `python midi_player.py output_music.mid --convert --output final_song.wav`
4. **Share**: Upload the .wav file to any audio platform

## Performance

- **Generation**: ~1-2 minutes for a typical dance video
- **Audio Conversion**: ~1-5 seconds (depending on method)
- **Playback**: Real-time

Enjoy your generated music! 🎵

