"""Quick start script for training pipeline"""

import subprocess
import sys
from pathlib import Path
import logging
import argparse

logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)
logger = logging.getLogger(__name__)


def run_command(cmd, description):
    """Run a shell command and log output"""
    logger.info(f"\n{'='*70}")
    logger.info(f"Step: {description}")
    logger.info(f"{'='*70}")
    logger.info(f"Command: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, check=True)
        logger.info(f"✓ {description} completed successfully\n")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ {description} failed with error code {e.returncode}")
        logger.error(f"Please fix the error and try again.\n")
        return False


def start_training_pipeline(video_dir, music_dir, config_file='configs/default.yaml'):
    """
    Execute the full training pipeline
    
    Args:
        video_dir: Path to source videos
        music_dir: Path to source MIDI files
        config_file: Path to config file
    """
    logger.info("\n")
    logger.info("╔" + "="*68 + "╗")
    logger.info("║" + " "*20 + "DANCE-TO-MUSIC TRAINING PIPELINE" + " "*14 + "║")
    logger.info("╚" + "="*68 + "╝")
    
    steps = [
        ({
            'cmd': [sys.executable, 'setup_training_dirs.py', '--video', video_dir, '--music', music_dir],
            'desc': '1. Organize Dataset'
        }),
        ({
            'cmd': [sys.executable, 'verify_dataset.py'],
            'desc': '2. Verify Dataset'
        }),
        ({
            'cmd': [sys.executable, 'src/prepare_data.py', 
                   '--video-dir', 'data/raw/videos',
                   '--music-dir', 'data/raw/music',
                   '--output-dir', 'data/processed',
                   '--config', config_file],
            'desc': '3. Prepare Data (Extract features & tokenize)'
        }),
        ({
            'cmd': [sys.executable, 'train.py', '--config', config_file],
            'desc': '4. Train Model'
        }),
    ]
    
    for step in steps:
        if not run_command(step['cmd'], step['desc']):
            logger.error(f"\nPipeline stopped at: {step['desc']}")
            logger.error("Please fix the issue and run again.")
            return False
        
        # Ask to continue (optional)
        if step != steps[-1]:
            response = input("\nContinue to next step? (y/n): ").strip().lower()
            if response != 'y':
                logger.info("Pipeline paused. Run individual commands manually or restart with this script.")
                return True
    
    logger.info("\n" + "="*70)
    logger.info("╔" + "="*68 + "╗")
    logger.info("║" + " "*15 + "Training Pipeline Completed Successfully!" + " "*11 + "║")
    logger.info("╚" + "="*68 + "╝")
    logger.info("\nNext steps:")
    logger.info("1. Check checkpoint: checkpoints/best_model.pt")
    logger.info("2. Generate music: python generate.py video.mp4 --model checkpoints/best_model.pt --listen")
    logger.info("3. Fine-tune: Edit configs/default.yaml and run training again\n")
    
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Dance-to-Music Training Pipeline")
    parser.add_argument('--video', type=str, required=True,
                       help='Path to folder with downloaded dance videos')
    parser.add_argument('--music', type=str, required=True,
                       help='Path to folder with downloaded MIDI files')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Config file path')
    parser.add_argument('--skip-setup', action='store_true',
                       help='Skip data setup (if already organized)')
    
    args = parser.parse_args()
    
    # Validate paths
    video_path = Path(args.video)
    music_path = Path(args.music)
    
    if not video_path.exists():
        logger.error(f"Video directory not found: {args.video}")
        sys.exit(1)
    
    if not music_path.exists():
        logger.error(f"Music directory not found: {args.music}")
        sys.exit(1)
    
    # Run pipeline
    success = start_training_pipeline(args.video, args.music, args.config)
    sys.exit(0 if success else 1)
