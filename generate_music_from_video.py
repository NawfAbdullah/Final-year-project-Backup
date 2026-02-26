#!/usr/bin/env python
"""
Generate music from a dance video using the trained model.

This script:
1. Takes a dance video as input
2. Extracts dance features (keypoints and motion)
3. Generates music conditioned on the dance
4. Saves the output as a MIDI file

Usage:
    python generate_music_from_video.py path/to/video.mp4
    python generate_music_from_video.py path/to/video.mp4 --output music.mid --temperature 0.8
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional
import numpy as np
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f"logs/generation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.inference import DanceToMusicInference, MusicPostprocessor
from src.dance_extractor import DanceFeatureExtractor


def validate_video(video_path: Path) -> bool:
    """Validate that video file exists and is readable"""
    if not video_path.exists():
        logger.error(f"Video file not found: {video_path}")
        return False
    
    if not video_path.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}:
        logger.warning(f"Unusual video format: {video_path.suffix}. Proceeding anyway...")
    
    return True


def get_model_checkpoint(model_path: Optional[str]) -> str:
    """Get the model checkpoint path"""
    if model_path:
        p = Path(model_path)
        if p.exists():
            return str(p)
        else:
            logger.error(f"Model path not found: {model_path}")
            sys.exit(1)
    
    # Default to best model
    default_path = Path("checkpoints/best_model.pt")
    if default_path.exists():
        logger.info(f"Using default model: {default_path}")
        return str(default_path)
    
    # Try latest checkpoint
    checkpoints_dir = Path("checkpoints")
    if checkpoints_dir.exists():
        latest = sorted(checkpoints_dir.glob("*.pt"))[-1]
        logger.info(f"Using latest checkpoint: {latest}")
        return str(latest)
    
    logger.error("No trained model found. Please train a model first.")
    sys.exit(1)


def generate_music(
    video_path: Path,
    model_path: str,
    config_path: str,
    output_path: Path,
    temperature: float = 1.0,
    top_k: int = 40,
    apply_postprocessing: bool = True,
    save_frames: bool = False,
    frames_dir: Optional[Path] = None
) -> bool:
    """
    Generate music from a dance video.
    
    Args:
        video_path: Path to input video
        model_path: Path to trained model
        config_path: Path to config file
        output_path: Path to save output MIDI
        temperature: Sampling temperature (higher = more random)
        top_k: Top-k filtering parameter
        apply_postprocessing: Whether to apply post-processing
        save_frames: Whether to save extracted frames
        frames_dir: Directory to save frames
        
    Returns:
        bool: Success status
    """
    try:
        logger.info("="*60)
        logger.info("Dance-to-Music Generation")
        logger.info("="*60)
        
        # Step 1: Initialize inference pipeline
        logger.info("\n1️⃣  Loading model...")
        inference = DanceToMusicInference(
            model_path=model_path,
            config_path=config_path,
            device='cpu'  # Use CPU for compatibility
        )
        logger.info("   ✓ Model loaded")
        
        # Step 2: Generate music from video
        logger.info("\n2️⃣  Generating music from video...")
        logger.info(f"   Video: {video_path}")
        logger.info(f"   Temperature: {temperature}")
        logger.info(f"   Top-k: {top_k}")
        
        midi = inference.generate_from_video(
            str(video_path),
            save_path=str(output_path),
            temperature=temperature,
            top_k=top_k
        )
        logger.info("   ✓ Music generated")
        
        # Step 3: Apply post-processing (optional)
        if apply_postprocessing:
            logger.info("\n3️⃣  Applying post-processing...")
            
            # Quantize timing
            logger.info("   - Quantizing timing...")
            midi = MusicPostprocessor.quantize_timing(midi, resolution=480)
            
            # Remove short notes
            logger.info("   - Removing short notes...")
            midi = MusicPostprocessor.remove_short_notes(midi, min_duration=0.05)
            
            # Smooth velocity
            logger.info("   - Smoothing velocity...")
            midi = MusicPostprocessor.smooth_velocity(midi, window_size=3)
            
            # Save post-processed version
            midi.write(str(output_path))
            logger.info("   ✓ Post-processing applied and saved")
        
        # Step 4: Generate summary
        logger.info("\n4️⃣  Generation Summary")
        logger.info("="*60)
        logger.info(f"Input video:        {video_path}")
        logger.info(f"Output MIDI:        {output_path}")
        logger.info(f"Model:              {model_path}")
        logger.info(f"Temperature:        {temperature}")
        logger.info(f"Top-k:              {top_k}")
        
        # MIDI statistics
        total_notes = sum(len(inst.notes) for inst in midi.instruments)
        total_duration = midi.get_end_time()
        num_instruments = len([i for i in midi.instruments if not i.is_drum])
        
        logger.info(f"Generated notes:    {total_notes}")
        logger.info(f"Duration:           {total_duration:.2f} seconds")
        logger.info(f"Instruments:        {num_instruments}")
        logger.info("="*60)
        
        logger.info("\n✅ Music generation complete!")
        logger.info(f"Output saved to: {output_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"\n❌ Error during generation: {e}", exc_info=True)
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Generate music from a dance video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python generate_music_from_video.py dance.mp4
  
  # Custom output path
  python generate_music_from_video.py dance.mp4 --output my_music.mid
  
  # Higher randomness (more creative)
  python generate_music_from_video.py dance.mp4 --temperature 1.5
  
  # Lower randomness (more conservative)
  python generate_music_from_video.py dance.mp4 --temperature 0.5
  
  # Use different model checkpoint
  python generate_music_from_video.py dance.mp4 --model checkpoints/epoch_25.pt
        """
    )
    
    parser.add_argument(
        "video",
        type=str,
        help="Path to input dance video (mp4, avi, mov, mkv, etc.)"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Path to save output MIDI file (default: based on video name)"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Path to trained model checkpoint (default: best_model.pt)"
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="configs/default.yaml",
        help="Path to config file"
    )
    
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=1.0,
        help="Sampling temperature (0.5=conservative, 1.0=balanced, 1.5+=creative)"
    )
    
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Top-k sampling parameter"
    )
    
    parser.add_argument(
        "--no-postprocessing",
        action="store_true",
        help="Skip post-processing step"
    )
    
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Save extracted video frames"
    )
    
    parser.add_argument(
        "--frames-dir",
        type=str,
        default=None,
        help="Directory to save frames (if --save-frames is used)"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    video_path = Path(args.video)
    if not validate_video(video_path):
        sys.exit(1)
    
    # Get output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = video_path.parent / f"{video_path.stem}_generated.mid"
    
    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Get model checkpoint
    model_path = get_model_checkpoint(args.model)
    
    # Validate config
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)
    
    # Generate music
    success = generate_music(
        video_path=video_path,
        model_path=model_path,
        config_path=str(config_path),
        output_path=output_path,
        temperature=args.temperature,
        top_k=args.top_k,
        apply_postprocessing=not args.no_postprocessing,
        save_frames=args.save_frames,
        frames_dir=Path(args.frames_dir) if args.frames_dir else None
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
