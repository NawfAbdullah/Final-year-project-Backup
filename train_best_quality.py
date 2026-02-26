"""
Optimized training script for best music quality results
Use this for final model training when you want the best quality output
"""

import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import yaml
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from src.music_generator import DanceToMusicModel
from src.trainer import DanceMusicDataset, Trainer


def train_best_quality():
    """
    Train with optimized hyperparameters for best music quality
    Takes longer but produces better results
    """
    
    # Optimized settings for quality
    config_path = "configs/default.yaml"
    data_dir = "data/processed"
    output_dir = "checkpoints"
    
    # Quality-focused settings
    epochs = 100
    batch_size = 8          # Smaller = more precise gradients
    learning_rate = 5e-4    # More conservative = more stable
    early_stopping_patience = 20
    warmup_steps = 2000
    
    # Setup
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*60)
    print("🎵 OPTIMAL QUALITY TRAINING MODE")
    print("="*60)
    print(f"Device: {device}")
    print(f"Epochs: {epochs} | Batch Size: {batch_size}")
    print(f"Learning Rate: {learning_rate} | Early Stopping: {early_stopping_patience}")
    print("="*60 + "\n")
    
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Create datasets
    print("📁 Loading datasets...")
    train_dataset = DanceMusicDataset(
        data_dir,
        max_dance_length=config['max_dance_length'],
        max_music_length=config['max_music_length'],
        split='train'
    )
    val_dataset = DanceMusicDataset(
        data_dir,
        max_dance_length=config['max_dance_length'],
        max_music_length=config['max_music_length'],
        split='val'
    )
    
    print(f"✓ Train: {len(train_dataset)} samples")
    print(f"✓ Val:   {len(val_dataset)} samples\n")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Create model
    print("🧠 Creating model...")
    model = DanceToMusicModel(
        dance_feature_dim=config['dance_feature_dim'],
        vocab_size=config['vocab_size'],
        condition_dim=config['condition_dim'],
        num_layers=config.get('num_layers', 4),
        num_heads=config.get('num_heads', 8),
        hidden_dim=config.get('hidden_dim', 512)
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Parameters: {total_params:,}\n")
    
    # Create trainer with optimized settings
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=learning_rate,
        weight_decay=config.get('weight_decay', 1e-4),
        warmup_steps=warmup_steps
    )
    
    # Training loop with quality monitoring
    best_loss = float('inf')
    patience_counter = 0
    best_epoch = 0
    
    print("🚀 Starting training...\n")
    print("Epoch | Train Loss | Val Loss | Patience | Status")
    print("------|------------|----------|----------|--------")
    
    for epoch in range(epochs):
        # Train
        train_metrics = trainer.train_epoch(train_loader)
        train_loss = train_metrics['train_loss']
        
        # Validate
        val_metrics = trainer.validate(val_loader)
        val_loss = val_metrics['val_loss']
        
        # Check improvement
        status = ""
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            best_epoch = epoch + 1
            
            # Save best model
            checkpoint_path = Path(output_dir) / "best_model.pt"
            trainer.save_checkpoint(str(checkpoint_path), {**train_metrics, **val_metrics})
            status = "✓ NEW BEST"
        else:
            patience_counter += 1
            status = f"{patience_counter}/{early_stopping_patience}"
            
            if patience_counter > early_stopping_patience:
                status = "→ STOPPING"
        
        # Save periodic checkpoints every 3 epochs
        if (epoch + 1) % 3 == 0 and patience_counter <= 5:
            checkpoint_path = Path(output_dir) / f"epoch_{epoch+1:03d}.pt"
            trainer.save_checkpoint(str(checkpoint_path), {**train_metrics, **val_metrics})
        
        # Print progress
        print(f"{epoch+1:5d} | {train_loss:10.4f} | {val_loss:8.4f} | {str(patience_counter):8s} | {status}")
        
        # Early stopping
        if patience_counter > early_stopping_patience:
            print(f"\n⏹️  Stopped at epoch {epoch+1} (no improvement for {early_stopping_patience} epochs)")
            break
    
    # Summary
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE")
    print("="*60)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Total epochs trained: {epoch+1}")
    print(f"Model: checkpoints/best_model.pt")
    print("="*60)
    print("\n🎵 Next: Generate music with")
    print(f"  python generate_simple.py your_dance.mp4\n")


if __name__ == "__main__":
    try:
        train_best_quality()
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
