"""
MIDI to Audio Conversion - Complete Guide
"""

GUIDE = """
╔══════════════════════════════════════════════════════════════════╗
║         🎵 MIDI to Audio Conversion Tools - Complete Guide       ║
╚══════════════════════════════════════════════════════════════════╝

✅ TWO CONVERSION SCRIPTS AVAILABLE:

1️⃣ SINGLE FILE CONVERTER (midi_to_wav.py)
   Convert one MIDI file to WAV audio

2️⃣ BATCH CONVERTER (batch_midi_to_wav.py)
   Convert multiple MIDI files matching a pattern


═══════════════════════════════════════════════════════════════════
📖 QUICK START
═══════════════════════════════════════════════════════════════════

Convert a single MIDI file:
  python midi_to_wav.py generated_music.mid

Convert with custom output name:
  python midi_to_wav.py generated_music.mid -o mymusic.wav

Convert all generated files at once:
  python batch_midi_to_wav.py "generated_*.mid" -o audio_files/


═══════════════════════════════════════════════════════════════════
🎛️ AVAILABLE OPTIONS
═══════════════════════════════════════════════════════════════════

Sample Rate (--sample-rate):
  ├─ 22050 Hz  (lower quality, smaller file)
  ├─ 44100 Hz  (CD quality, recommended) ✓
  ├─ 48000 Hz  (high quality, larger file)
  └─ 96000 Hz  (professional quality, very large)

  Example:
    python midi_to_wav.py music.mid --sample-rate 48000

Velocity (--velocity):
  ├─ 0.5  (quiet, soft)
  ├─ 1.0  (normal/balanced) ✓
  ├─ 1.5  (loud, bright)
  └─ 2.0  (very loud, intense)

  Example:
    python midi_to_wav.py music.mid --velocity 1.5


═══════════════════════════════════════════════════════════════════
📂 BATCH CONVERSION EXAMPLES
═══════════════════════════════════════════════════════════════════

Convert all generated files:
  python batch_midi_to_wav.py "generated_*.mid"

Convert to a specific folder:
  python batch_midi_to_wav.py "generated_*.mid" -o wav_output/

Convert with high quality:
  python batch_midi_to_wav.py "generated_*.mid" --sample-rate 48000

Convert with louder volume:
  python batch_midi_to_wav.py "generated_*.mid" --velocity 1.5

Convert all MIDI files:
  python batch_midi_to_wav.py "*.mid"


═══════════════════════════════════════════════════════════════════
📊 OUTPUT SPECIFICATIONS
═══════════════════════════════════════════════════════════════════

WAV Format Details:
  • Format: WAV (uncompressed PCM audio)
  • Bit Depth: 16-bit (CD quality)
  • Channels: Mono (single channel)
  • Playable: Windows/Mac/Linux media players
  • File Size: ~230 MB per minute at 44100 Hz

Synthesis Method:
  • Algorithm: Sinusoidal synthesis (sine waves)
  • Envelope: Fade in/out to prevent clicks
  • Normalization: Automatic clipping prevention
  • Fidelity: Good approximation of MIDI instruments


═══════════════════════════════════════════════════════════════════
⚙️ ADVANCED USAGE
═══════════════════════════════════════════════════════════════════

1. Convert and customize pitch/loudness:

   # Louder version (for quiet MIDI)
   python midi_to_wav.py music.mid -o music_loud.wav --velocity 2.0

   # Quieter version (for loud MIDI)
   python midi_to_wav.py music.mid -o music_soft.wav --velocity 0.5

   # High quality version
   python midi_to_wav.py music.mid -o music_hq.wav --sample-rate 96000

2. Batch convert specific styles:

   # Convert only "creative" versions
   python batch_midi_to_wav.py "generated_*_creative.mid" -o creative_audio/

   # Convert only "classical" versions  
   python batch_midi_to_wav.py "generated_*_classical.mid" -o classical_audio/

   # Convert only "balanced" versions
   python batch_midi_to_wav.py "generated_*_balanced.mid" -o balanced_audio/

3. Process with multiple variations:

   # Create standard quality version
   python batch_midi_to_wav.py "*.mid" -o audio_quality_44/ --sample-rate 44100

   # Create high quality version
   python batch_midi_to_wav.py "*.mid" -o audio_quality_96/ --sample-rate 96000

   # Create louder version
   python batch_midi_to_wav.py "*.mid" -o audio_loud/ --velocity 1.5


═══════════════════════════════════════════════════════════════════
🎵 CURRENT GENERATED FILES
═══════════════════════════════════════════════════════════════════

Generated MIDI Files:
  • generated_music.mid (1 file)
  • generated_gBR_*.mid (15 files)
    ├─ 5 samples × 3 styles (classical/balanced/creative)

Converted Audio Files:
  • audio_samples/ (15 WAV files from batch conversion)
    ├─ Size: ~315 MB total
    ├─ Playable on any media player
    └─ Ready for video integration


═══════════════════════════════════════════════════════════════════
💡 TIPS & BEST PRACTICES
═══════════════════════════════════════════════════════════════════

✓ DO:
  • Use 44100 Hz for standard playback (good quality)
  • Use 48000+ Hz for professional/high-quality versions
  • Adjust velocity based on the generated MIDI loudness
  • Keep smaller sample rates if disk space is limited
  • Batch convert multiple files at once

✗ DON'T:
  • Use 96000 Hz for every file (huge file sizes)
  • Set velocity above 2.0 (risk of audio distortion)
  • Convert the same file multiple times (overwrites)
  • Use very small velocity (inaudible output)


═══════════════════════════════════════════════════════════════════
🎬 INTEGRATION WITH VIDEO
═══════════════════════════════════════════════════════════════════

After converting MIDI to WAV, you can:

1. Add audio to dance video:
   • Use FFmpeg to add WAV as soundtrack
   • Use video editing software (Adobe Premiere, DaVinci Resolve)
   • Use Python script with moviepy library

2. Create synchronized video:
   • Load dance video and generated audio
   • Sync timing and duration
   • Export combined video file

3. Example with FFmpeg:
   ffmpeg -i dance_video.mp4 -i generated_music.wav -c:v copy -c:a aac output.mp4


═══════════════════════════════════════════════════════════════════
❓ TROUBLESHOOTING
═══════════════════════════════════════════════════════════════════

Problem: "WAV file sounds quiet/loud"
Solution: Adjust --velocity parameter
  - Quiet? Use: --velocity 1.5 or 2.0
  - Loud? Use: --velocity 0.5 or 0.7

Problem: "File is too large"
Solution: Use lower sample rate
  - Use: --sample-rate 22050 (smaller, acceptable quality)
  - Or: --sample-rate 44100 (good balance)

Problem: "Audio quality is poor"
Solution: Increase sample rate
  - Use: --sample-rate 48000 (better)
  - Use: --sample-rate 96000 (best, but large files)

Problem: "Cannot play WAV file"
Solution: 
  - Update your media player
  - Use VLC Media Player (free, plays any format)
  - Convert WAV to another format (MP3, OGG, etc.)


═══════════════════════════════════════════════════════════════════
🔄 CONVERSION WORKFLOW
═══════════════════════════════════════════════════════════════════

Step 1: Train model
  python train_simple.py

Step 2: Generate MIDI from dance
  python demo_music_generation.py

Step 3: Convert MIDI to audio
  python batch_midi_to_wav.py "generated_*.mid" -o audio/

Step 4: Integrate with video
  ffmpeg -i video.mp4 -i audio/music.wav -c:v copy output.mp4

Step 5: Share/publish result!


═══════════════════════════════════════════════════════════════════

Ready to convert! 🎵

"""

if __name__ == '__main__':
    print(GUIDE)
