"""Main training script for dance-to-music model"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Setup logging
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

log_file = log_dir / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.music_generator import DanceToMusicModel
from src.trainer import DanceMusicDataset, Trainer


def main():
    parser = argparse.ArgumentParser(description="Train dance-to-music model")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Path to prepared dataset"
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--output-dir",
        default="checkpoints",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (overrides config)"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Learning rate (overrides config)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of epochs (overrides config)"
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use for training"
    )
    
    args = parser.parse_args()
    
    # Load config
    logger.info(f"Loading config from {args.config}")
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    # Override config with command line args
    if args.batch_size:
        config['batch_size'] = args.batch_size
    if args.learning_rate:
        config['learning_rate'] = args.learning_rate
    if args.epochs:
        config['num_epochs'] = args.epochs
    
    config['data_dir'] = args.data_dir
    
    # Setup device
    if args.device == "auto":
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    logger.info(f"Using device: {device}")
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Check if data exists
    data_dir = Path(config['data_dir'])
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        logger.info("Please run: python prepare_data.py")
        return False
    
    # Create datasets
    logger.info("Loading datasets...")
    try:
        train_dataset = DanceMusicDataset(
            str(data_dir),
            max_dance_length=config['max_dance_length'],
            max_music_length=config['max_music_length'],
            split='train'
        )
        val_dataset = DanceMusicDataset(
            str(data_dir),
            max_dance_length=config['max_dance_length'],
            max_music_length=config['max_music_length'],
            split='val'
        )
        
        logger.info(f"Train samples: {len(train_dataset)}")
        logger.info(f"Val samples: {len(val_dataset)}")
    except Exception as e:
        logger.error(f"Error loading datasets: {e}")
        logger.info("Make sure to run: python prepare_data.py")
        return False
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,  # Set to 0 for Windows compatibility, increase if on Linux
        pin_memory=device.type == 'cuda'
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == 'cuda'
    )
    
    # Create model
    logger.info("Creating model...")
    model = DanceToMusicModel(
        dance_feature_dim=config['dance_feature_dim'],
        vocab_size=config['vocab_size'],
        condition_dim=config['condition_dim'],
        num_layers=config.get('num_layers', 4),
        num_heads=config.get('num_heads', 8),
        hidden_dim=config.get('hidden_dim', 512)
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {total_params:,} (trainable: {trainable_params:,})")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=config['learning_rate'],
        weight_decay=config.get('weight_decay', 1e-4),
        warmup_steps=config.get('warmup_steps', 1000)
    )
    
    # Load checkpoint if provided
    start_epoch = 0
    if args.checkpoint:
        logger.info(f"Loading checkpoint from {args.checkpoint}")
        try:
            trainer.load_checkpoint(args.checkpoint)
            start_epoch = trainer.current_step // len(train_loader)
        except Exception as e:
            logger.warning(f"Error loading checkpoint: {e}")
    
    # Training loop
    logger.info(f"\n{'='*60}")
    logger.info(f"Starting training for {config['num_epochs']} epochs")
    logger.info(f"Batch size: {config['batch_size']}")
    logger.info(f"Learning rate: {config['learning_rate']}")
    logger.info(f"{'='*60}\n")
    
    best_val_loss = float('inf')
    
    for epoch in range(start_epoch, config['num_epochs']):
        logger.info(f"\n{'─'*60}")
        logger.info(f"Epoch {epoch+1}/{config['num_epochs']}")
        logger.info(f"{'─'*60}")
        
        # Train
        train_metrics = trainer.train_epoch(train_loader)
        
        # Validate
        val_metrics = trainer.validate(val_loader)
        
        # Log metrics
        train_loss = train_metrics['train_loss']
        val_loss = val_metrics['val_loss']
        
        logger.info(f"Train loss: {train_loss:.4f}")
        logger.info(f"Val loss:   {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = output_path / "best_model.pt"
            trainer.save_checkpoint(str(checkpoint_path), {**train_metrics, **val_metrics})
            logger.info(f"[BEST] New best model saved (val_loss: {val_loss:.4f})")
        
        # Save periodic checkpoint
        if (epoch + 1) % 5 == 0:
            checkpoint_path = output_path / f"epoch_{epoch+1:03d}.pt"
            trainer.save_checkpoint(str(checkpoint_path), {**train_metrics, **val_metrics})
    
    logger.info(f"\n{'='*60}")
    logger.info("Training complete!")
    logger.info(f"Best validation loss: {best_val_loss:.4f}")
    logger.info(f"Checkpoints saved to: {output_path.absolute()}")
    logger.info(f"Logs saved to: {log_file.absolute()}")
    logger.info(f"{'='*60}\n")
    
    return True


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
