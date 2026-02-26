"""
Quick guide for generating music from dance
"""

print("""
╔═════════════════════════════════════════════════════════════════╗
║          🎵 Dance-to-Music Generation System Ready! 🎵           ║
╚═════════════════════════════════════════════════════════════════╝

✅ MODEL TRAINED AND READY
   • Best model: checkpoints/best_model.pt
   • Training complete: 50 epochs with loss reduction 4.16 → 2.94
   • Parameters: 1.9M (optimized for CPU inference)

🎬 GENERATION METHODS:

1. From Dataset Sample (Quick Start)
   ─────────────────────────────────
   python generate_from_dataset.py \\
     --sample 0 \\
     --output my_music.mid \\
     --temperature 1.2 \\
     --top-k 100

2. From Specific Data File
   ───────────────────────
   python generate_from_dataset.py \\
     --data-file "gBR_sFM_c01_d05_mBR3_ch10" \\
     --output music.mid

3. Batch Generation (Multiple Styles)
   ──────────────────────────────────
   python demo_music_generation.py

📝 PARAMETERS:

   Temperature (default: 1.2)
   • 0.5 - Conservative, repetitive
   • 1.0 - Balanced, coherent
   • 1.5 - Creative, varied
   • 2.0+ - Chaotic, random

   Top-K (default: 100)
   • 30-50   - Consistent style
   • 100-150 - Balanced variety
   • 200+    - Maximum diversity

🎹 UNDERSTANDING OUTPUT:

   Each generated MIDI file contains:
   • 512 notes (4.3 seconds at 0.5s per note)
   • Piano (program 0) or configurable
   • Tokens mapped to MIDI pitches (0-127)
   • Generated based on dance motion

📊 GENERATED SAMPLES:

   ✓ generated_music.mid
     └─ Single sample from first training file

   ✓ generated_gBR_*.mid (15 files)
     └─ 5 dance samples × 3 styles each
        • Classical (temp=0.8, conservative)
        • Balanced (temp=1.0, recommended)
        • Creative (temp=1.5, varied)

🚀 NEXT STEPS:

   1. Try different temperature/top-k values
   2. Extract audio from MIDI files
   3. Combine with actual dance videos
   4. Fine-tune model on specific dance styles
   5. Increase model size for better quality
   6. Train on more dance-music pairs

💡 TIPS:

   • For fast inference: Use smaller models
   • For quality: Increase sequence lengths
   • For diversity: Higher temperature + top-k
   • For consistency: Lower temperature + top-k

📁 KEY FILES:

   • src/music_generator.py  - Model architecture
   • src/inference.py        - Inference pipeline
   • src/dance_extractor.py  - Feature extraction
   • generate_from_dataset.py - Main generation script
   • demo_music_generation.py - Batch generation

🎯 CUSTOMIZE GENERATION:

   Edit generate_from_dataset.py to:
   • Change MIDI instrument (line ~70)
   • Adjust note duration (beat_duration)
   • Add post-processing effects
   • Export to audio formats

═════════════════════════════════════════════════════════════════

Ready to create more music! 🎵

""")
