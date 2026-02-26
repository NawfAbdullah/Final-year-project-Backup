"""
One-command setup for training with pre-extracted keypoints

This script handles the complete setup pipeline:
1. Validates keypoints files
2. Generates synthetic MIDI (for initial testing)
3. Prepares dataset
4. Ready for training
"""

import subprocess
import sys
import logging
from pathlib import Path
import argparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_command(cmd, description):
    """Run a command and log the result"""
    logger.info(f"\n{'='*60}")
    logger.info(f"Step: {description}")
    logger.info(f"{'='*60}")
    
    try:
        result = subprocess.run(cmd, shell=True, capture_output=False)
        if result.returncode != 0:
            logger.error(f"Failed: {description}")
            return False
        logger.info(f"✓ Success: {description}")
        return True
    except Exception as e:
        logger.error(f"Error running: {description}")
        logger.error(f"  {e}")
        return False


def setup_from_keypoints(
    keypoints_dir: str = "data/keypoints3d",
    music_dir: str = "data/raw/music",
    output_dir: str = "data/processed",
    generate_synthetic: bool = True,
    skip_validation: bool = False,
    config_path: str = "configs/default.yaml"
):
    """
    Setup complete training pipeline from pre-extracted keypoints.
    
    Args:
        keypoints_dir: Directory with keypoint pickle files
        music_dir: Directory for MIDI files
        output_dir: Output directory for processed data
        generate_synthetic: Whether to generate synthetic MIDI for testing
        skip_validation: Skip validation step
        config_path: Path to config file
    """
    logger.info("\n" + "="*60)
    logger.info("Dance-to-Music Training Setup from Keypoints")
    logger.info("="*60)
    
    # Create directories
    Path(music_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Step 1: Validate keypoints
    if not skip_validation:
        cmd = f"python -m src.keypoints_utils --keypoints-dir {keypoints_dir} --action validate"
        if not run_command(cmd, "Validate keypoint files"):
            logger.warning("Validation failed, but continuing...")
    
    # Step 2: Extract metadata
    cmd = f"python -m src.keypoints_utils --keypoints-dir {keypoints_dir} --action metadata"
    run_command(cmd, "Extract keypoints metadata")
    
    # Step 3: Generate synthetic MIDI (for testing)
    if generate_synthetic:
        cmd = f"python -m src.synthetic_midi_generator --keypoints-dir {keypoints_dir} --output-dir {music_dir}"
        run_command(cmd, "Generate synthetic MIDI files")
    else:
        logger.info("\n" + "="*60)
        logger.info("Step: Generate MIDI mapping template")
        logger.info("="*60)
        cmd = f"python -m src.keypoints_utils --keypoints-dir {keypoints_dir} --action mapping"
        run_command(cmd, "Create MIDI mapping template")
        logger.info("\nNote: You can now fill in the midi_mapping.json file with real MIDI paths")
    
    # Step 4: Prepare dataset
    cmd = (
        f"python -m src.prepare_data_from_keypoints "
        f"--keypoints-dir {keypoints_dir} "
        f"--music-dir {music_dir} "
        f"--output-dir {output_dir} "
        f"--config {config_path}"
    )
    if not run_command(cmd, "Prepare training dataset"):
        logger.error("Dataset preparation failed!")
        return False
    
    # Step 5: Summary
    logger.info("\n" + "="*60)
    logger.info("Setup Complete!")
    logger.info("="*60)
    logger.info(f"Keypoints directory: {keypoints_dir}")
    logger.info(f"MIDI directory: {music_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("\nNext steps:")
    logger.info("1. Review the prepared data:")
    logger.info(f"   - Training samples: {output_dir}/train/")
    logger.info(f"   - Validation samples: {output_dir}/val/")
    logger.info(f"   - Test samples: {output_dir}/test/")
    logger.info("\n2. Start training:")
    logger.info(f"   python train.py --config {config_path}")
    logger.info("\n3. Generate music from new videos:")
    logger.info(f"   python generate.py video.mp4 --output music.mid")
    logger.info("="*60 + "\n")
    
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Setup training pipeline from pre-extracted keypoints"
    )
    parser.add_argument(
        '--keypoints-dir',
        type=str,
        default='data/keypoints3d',
        help='Directory with pre-extracted 3D keypoints'
    )
    parser.add_argument(
        '--music-dir',
        type=str,
        default='data/raw/music',
        help='Directory for MIDI files'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/processed',
        help='Output directory for processed data'
    )
    parser.add_argument(
        '--generate-synthetic',
        action='store_true',
        default=True,
        help='Generate synthetic MIDI for testing (default: True)'
    )
    parser.add_argument(
        '--no-synthetic',
        dest='generate_synthetic',
        action='store_false',
        help='Do not generate synthetic MIDI (useful if you have real MIDI files)'
    )
    parser.add_argument(
        '--skip-validation',
        action='store_true',
        help='Skip validation step'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Config file path'
    )
    
    args = parser.parse_args()
    
    success = setup_from_keypoints(
        args.keypoints_dir,
        args.music_dir,
        args.output_dir,
        args.generate_synthetic,
        args.skip_validation,
        args.config
    )
    
    sys.exit(0 if success else 1)
