"""
Simple, focused training script for dance-to-music model
Focuses on quality results without excessive logging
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


def train():
    # Configuration
    config_path = "configs/default.yaml"
    data_dir = "data/processed"
    output_dir = "checkpoints"
    epochs = 50
    batch_size = 16
    learning_rate = 1e-3
    early_stopping_patience = 10
    
    # Setup
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"🎵 Dance-to-Music Training")
    print(f"Device: {device}")
    print(f"Epochs: {epochs}, Batch Size: {batch_size}")
    print(f"Learning Rate: {learning_rate}\n")
    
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
    
    print(f"   Train samples: {len(train_dataset)}")
    print(f"   Val samples: {len(val_dataset)}\n")
    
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
    print(f"   Total parameters: {total_params:,}\n")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=learning_rate,
        weight_decay=config.get('weight_decay', 1e-4),
        warmup_steps=config.get('warmup_steps', 1000)
    )
    
    # Training loop with early stopping
    best_loss = float('inf')
    patience_counter = 0
    
    print("🚀 Starting training...\n")
    print("Epoch | Train Loss | Val Loss | Status")
    print("------|------------|----------|--------")
    
    for epoch in range(epochs):
        # Train
        train_metrics = trainer.train_epoch(train_loader)
        train_loss = train_metrics['train_loss']
        
        # Validate
        val_metrics = trainer.validate(val_loader)
        val_loss = val_metrics['val_loss']
        
        # Print progress
        status = ""
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            # Save best model
            checkpoint_path = Path(output_dir) / "best_model.pt"
            trainer.save_checkpoint(str(checkpoint_path), {**train_metrics, **val_metrics})
            status = "✓ BEST"
        else:
            patience_counter += 1
            if patience_counter > early_stopping_patience:
                status = "STOPPED"
        
        # Periodic save every 5 epochs
        if (epoch + 1) % 5 == 0:
            checkpoint_path = Path(output_dir) / f"epoch_{epoch+1:02d}.pt"
            trainer.save_checkpoint(str(checkpoint_path), {**train_metrics, **val_metrics})
        
        print(f"{epoch+1:5d} | {train_loss:10.4f} | {val_loss:8.4f} | {status}")
        
        # Early stopping
        if patience_counter > early_stopping_patience:
            print(f"\n⏹️  Early stopping at epoch {epoch+1}")
            break
    
    print("\n" + "="*50)
    print("✅ Training Complete!")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Checkpoints saved to: {Path(output_dir).absolute()}")
    print("="*50)


if __name__ == "__main__":
    try:
        train()
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
