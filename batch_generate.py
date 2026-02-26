#!/usr/bin/env python
"""
Batch process multiple dance videos to generate music.

This script processes a directory of videos and generates music for each one.

Usage:
    python batch_generate.py input_dir output_dir
    python batch_generate.py videos/ music/ --temperature 1.0
"""

import argparse
import sys
import logging
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))

from src.inference import DanceToMusicInference, MusicPostprocessor


def process_videos(
    input_dir: Path,
    output_dir: Path,
    model_path: str,
    config_path: str,
    temperature: float = 1.0,
    top_k: int = 40,
    apply_postprocessing: bool = True,
    skip_existing: bool = False,
    pattern: str = "*.mp4"
):
    """
    Process multiple dance videos and generate music for each.
    
    Args:
        input_dir: Directory containing video files
        output_dir: Directory to save generated MIDI files
        model_path: Path to trained model
        config_path: Path to config file
        temperature: Sampling temperature
        top_k: Top-k parameter
        apply_postprocessing: Apply post-processing
        skip_existing: Skip if output file already exists
        pattern: File pattern to match (default: *.mp4)
    """
    
    # Setup
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if not input_path.exists():
        logger.error(f"Input directory not found: {input_path}")
        return False
    
    # Find video files
    video_files = sorted(input_path.glob(pattern))
    
    if not video_files:
        logger.warning(f"No video files found matching '{pattern}' in {input_path}")
        return False
    
    logger.info(f"Found {len(video_files)} video files to process")
    
    # Initialize generator
    logger.info("Loading model...")
    try:
        generator = DanceToMusicInference(
            model_path=model_path,
            config_path=config_path,
            device="cpu"
        )
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False
    
    # Process results
    results = {
        "total": len(video_files),
        "successful": 0,
        "failed": 0,
        "skipped": 0,
        "failed_files": [],
        "start_time": datetime.now().isoformat(),
        "parameters": {
            "temperature": temperature,
            "top_k": top_k,
            "model": model_path,
            "config": config_path
        },
        "files": []
    }
    
    # Process each video
    logger.info("\nProcessing videos...")
    logger.info("="*60)
    
    for video_file in tqdm(video_files, desc="Processing"):
        output_file = output_path / f"{video_file.stem}.mid"
        
        # Check if output exists
        if skip_existing and output_file.exists():
            logger.info(f"⏭️  Skipping: {video_file.name} (output exists)")
            results["skipped"] += 1
            continue
        
        try:
            logger.info(f"🎬 Processing: {video_file.name}")
            
            # Generate music
            midi = generator.generate_from_video(
                str(video_file),
                save_path=None,
                temperature=temperature,
                top_k=top_k
            )
            
            # Post-process
            if apply_postprocessing:
                midi = MusicPostprocessor.apply_all(midi)
            
            # Save
            midi.write(str(output_file))
            
            # Get MIDI stats
            num_notes = sum(len(inst.notes) for inst in midi.instruments)
            duration = midi.get_end_time()
            num_instruments = len(midi.instruments)
            
            logger.info(f"   ✓ Saved: {output_file.name} ({num_notes} notes, {duration:.1f}s)")
            
            results["successful"] += 1
            results["files"].append({
                "input": str(video_file),
                "output": str(output_file),
                "notes": num_notes,
                "duration": duration,
                "instruments": num_instruments,
                "status": "success"
            })
            
        except Exception as e:
            logger.error(f"   ❌ Error: {e}")
            results["failed"] += 1
            results["failed_files"].append({
                "file": str(video_file),
                "error": str(e)
            })
            results["files"].append({
                "input": str(video_file),
                "status": "failed",
                "error": str(e)
            })
    
    # Save results
    results["end_time"] = datetime.now().isoformat()
    results_file = output_path / "batch_results.json"
    
    try:
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to save results JSON: {e}")
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("Batch Processing Complete!")
    logger.info("="*60)
    logger.info(f"Total videos:     {results['total']}")
    logger.info(f"Successful:       {results['successful']} ✓")
    logger.info(f"Failed:           {results['failed']} ❌")
    logger.info(f"Skipped:          {results['skipped']} ⏭️")
    logger.info(f"Success rate:     {100*results['successful']/results['total']:.1f}%")
    logger.info(f"Output directory: {output_path}")
    logger.info(f"Results saved to: {results_file}")
    logger.info("="*60)
    
    if results["failed"] > 0:
        logger.warning(f"\nFailed files:")
        for item in results["failed_files"]:
            logger.warning(f"  - {item['file']}: {item['error']}")
    
    return results["failed"] == 0


def main():
    parser = argparse.ArgumentParser(
        description="Batch generate music from multiple dance videos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all MP4 files in a directory
  python batch_generate.py videos/ output/
  
  # Process with custom temperature
  python batch_generate.py videos/ output/ --temperature 1.2
  
  # Process AVI files instead
  python batch_generate.py videos/ output/ --pattern "*.avi"
  
  # Skip existing outputs
  python batch_generate.py videos/ output/ --skip-existing
  
  # Use different model
  python batch_generate.py videos/ output/ --model checkpoints/epoch_30.pt
        """
    )
    
    parser.add_argument(
        "input_dir",
        type=str,
        help="Directory containing video files"
    )
    
    parser.add_argument(
        "output_dir",
        type=str,
        help="Directory to save generated MIDI files"
    )
    
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.mp4",
        help="File pattern to match (default: *.mp4)"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="checkpoints/best_model.pt",
        help="Path to trained model"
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
        help="Sampling temperature"
    )
    
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Top-k parameter"
    )
    
    parser.add_argument(
        "--no-postprocessing",
        action="store_true",
        help="Skip post-processing"
    )
    
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip if output already exists"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    input_path = Path(args.input_dir)
    if not input_path.exists():
        logger.error(f"Input directory not found: {input_path}")
        sys.exit(1)
    
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)
    
    # Run batch processing
    success = process_videos(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_path=args.model,
        config_path=str(config_path),
        temperature=args.temperature,
        top_k=args.top_k,
        apply_postprocessing=not args.no_postprocessing,
        skip_existing=args.skip_existing,
        pattern=args.pattern
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
