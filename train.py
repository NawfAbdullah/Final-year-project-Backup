"""Main training script"""

import argparse
import logging
import torch
from pathlib import Path
import yaml

from src.music_generator import DanceToMusicModel
from src.trainer import train_model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train dance-to-music model")
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to resume from checkpoint')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    # Setup device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create checkpoints directory
    Path('checkpoints').mkdir(exist_ok=True)
    
    logger.info("Starting training...")
    logger.info(f"Config: {args.config}")
    
    # Train
    train_model(args.config)


if __name__ == '__main__':
    main()
