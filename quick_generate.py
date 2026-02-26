#!/usr/bin/env python
"""
Quick script to generate music from a dance video.

Simple usage:
    python quick_generate.py video.mp4
    python quick_generate.py video.mp4 music_output.mid
"""

import sys
from pathlib import Path

def main():
    if len(sys.argv) < 2:
        print("Usage: python quick_generate.py <video.mp4> [output.mid]")
        print("\nExamples:")
        print("  python quick_generate.py my_dance.mp4")
        print("  python quick_generate.py my_dance.mp4 my_music.mid")
        sys.exit(1)
    
    video_path = Path(sys.argv[1])
    
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)
    
    # Output path
    if len(sys.argv) > 2:
        output_path = sys.argv[2]
    else:
        output_path = f"{video_path.stem}_music.mid"
    
    print(f"🎬 Input video: {video_path}")
    print(f"🎵 Output music: {output_path}")
    print()
    
    # Import and run
    sys.path.insert(0, str(Path(__file__).parent))
    
    from src.inference import DanceToMusicInference, MusicPostprocessor
    import logging
    
    logging.basicConfig(level=logging.INFO)
    
    try:
        # Generate music
        print("Loading model...")
        generator = DanceToMusicInference(
            "checkpoints/best_model.pt",
            "configs/default.yaml",
            device="cpu"
        )
        
        print("Generating music from video...")
        midi = generator.generate_from_video(
            str(video_path),
            save_path=output_path
        )
        
        print("Post-processing...")
        midi = MusicPostprocessor.apply_all(midi)
        midi.write(output_path)
        
        print(f"\n✅ Success! Music saved to: {output_path}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
