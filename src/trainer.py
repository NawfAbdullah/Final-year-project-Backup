"""Training pipeline for dance-to-music model"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
from tqdm import tqdm
import yaml

logger = logging.getLogger(__name__)


class DanceMusicDataset(Dataset):
    """Dataset for dance video and corresponding music pairs"""
    
    def __init__(
        self,
        data_dir: str,
        max_dance_length: int = 512,
        max_music_length: int = 1024,
        split: str = 'train'
    ):
        """
        Args:
            data_dir: Directory containing preprocessed dance and music features
            max_dance_length: Maximum dance feature sequence length
            max_music_length: Maximum music token sequence length
            split: 'train', 'val', or 'test'
        """
        self.data_dir = Path(data_dir)
        self.max_dance_length = max_dance_length
        self.max_music_length = max_music_length
        self.split = split
        
        # Load file list
        split_file = self.data_dir / f"{split}_files.txt"
        if split_file.exists():
            with open(split_file) as f:
                self.file_list = [line.strip() for line in f]
        else:
            # Fallback: list all npz files
            self.file_list = list((self.data_dir / split).glob("*.npz"))
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx) -> Dict:
        """Load dance-music pair"""
        file_path = self.data_dir / self.split / f"{self.file_list[idx]}.npz"
        
        try:
            data = np.load(file_path)
            dance_features = torch.tensor(data['dance_features'], dtype=torch.float32)
            music_tokens = torch.tensor(data['music_tokens'], dtype=torch.long)
        except:
            # Return zeros on load error
            dance_features = torch.zeros(self.max_dance_length, 100, dtype=torch.float32)
            music_tokens = torch.zeros(self.max_music_length, dtype=torch.long)
        
        # Pad sequences
        dance_features = self._pad_sequence(dance_features, self.max_dance_length)
        music_tokens = self._pad_sequence(music_tokens, self.max_music_length)
        
        return {
            'dance_features': dance_features,
            'music_tokens': music_tokens,
            'file_id': str(self.file_list[idx])
        }
    
    @staticmethod
    def _pad_sequence(seq: torch.Tensor, max_len: int) -> torch.Tensor:
        """Pad or truncate sequence"""
        if len(seq) > max_len:
            return seq[:max_len]
        else:
            pad_length = max_len - len(seq)
            return torch.nn.functional.pad(seq, (0, pad_length) if seq.dim() == 1 else (0, 0, 0, pad_length))


class Trainer:
    """Training loop for dance-to-music model"""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        warmup_steps: int = 10000
    ):
        """
        Args:
            model: Dance-to-music model
            device: torch device
            learning_rate: Initial learning rate
            weight_decay: L2 regularization
            warmup_steps: Learning rate warmup steps
        """
        self.model = model
        self.device = device
        self.learning_rate = learning_rate
        self.warmup_steps = warmup_steps
        
        self.optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.criterion = nn.CrossEntropyLoss(ignore_index=256)  # Assuming pad token is 256
        
        self.current_step = 0
        self.best_loss = float('inf')
    
    def train_epoch(self, train_loader: DataLoader) -> Dict:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for batch in pbar:
            dance_features = batch['dance_features'].to(self.device)
            music_tokens = batch['music_tokens'].to(self.device)
            
            # Forward pass
            logits = self.model(dance_features, music_tokens)
            
            # Loss computation
            loss = self.criterion(
                logits.view(-1, logits.size(-1)),
                music_tokens.view(-1)
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            # Learning rate warmup
            self._update_learning_rate()
            
            total_loss += loss.item()
            num_batches += 1
            self.current_step += 1
            
            pbar.set_postfix({'loss': total_loss / num_batches})
        
        avg_loss = total_loss / num_batches
        return {'train_loss': avg_loss}
    
    def validate(self, val_loader: DataLoader) -> Dict:
        """Validate model"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                dance_features = batch['dance_features'].to(self.device)
                music_tokens = batch['music_tokens'].to(self.device)
                
                logits = self.model(dance_features, music_tokens)
                loss = self.criterion(
                    logits.view(-1, logits.size(-1)),
                    music_tokens.view(-1)
                )
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        return {'val_loss': avg_loss}
    
    def _update_learning_rate(self):
        """Update learning rate with warmup schedule"""
        if self.current_step < self.warmup_steps:
            lr = self.learning_rate * (self.current_step / self.warmup_steps)
        else:
            # Cosine annealing after warmup
            progress = (self.current_step - self.warmup_steps) / max(1, self.current_step - self.warmup_steps)
            lr = self.learning_rate * 0.5 * (1 + np.cos(np.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def save_checkpoint(self, path: str, metrics: Dict):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'current_step': self.current_step,
            'metrics': metrics
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_step = checkpoint['current_step']
        logger.info(f"Loaded checkpoint from {path}")


def train_model(config_path: str):
    """Main training script"""
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create datasets
    train_dataset = DanceMusicDataset(
        config['data_dir'],
        max_dance_length=config['max_dance_length'],
        max_music_length=config['max_music_length'],
        split='train'
    )
    val_dataset = DanceMusicDataset(
        config['data_dir'],
        max_dance_length=config['max_dance_length'],
        max_music_length=config['max_music_length'],
        split='val'
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=4
    )
    
    # Import model
    from src.music_generator import DanceToMusicModel
    
    model = DanceToMusicModel(
        dance_feature_dim=config['dance_feature_dim'],
        vocab_size=config['vocab_size'],
        condition_dim=config['condition_dim']
    ).to(device)
    
    # Create trainer
    trainer = Trainer(model, device, learning_rate=config['learning_rate'])
    
    # Training loop
    logger.info(f"Starting training for {config['num_epochs']} epochs")
    for epoch in range(config['num_epochs']):
        logger.info(f"\nEpoch {epoch+1}/{config['num_epochs']}")
        
        # Train
        train_metrics = trainer.train_epoch(train_loader)
        
        # Validate
        val_metrics = trainer.validate(val_loader)
        
        # Log metrics
        metrics = {**train_metrics, **val_metrics}
        logger.info(f"Train loss: {train_metrics['train_loss']:.4f}, Val loss: {val_metrics['val_loss']:.4f}")
        
        # Save best model
        if val_metrics['val_loss'] < trainer.best_loss:
            trainer.best_loss = val_metrics['val_loss']
            trainer.save_checkpoint(f"checkpoints/best_model.pt", metrics)
        
        # Save periodic checkpoint
        if (epoch + 1) % 5 == 0:
            trainer.save_checkpoint(f"checkpoints/epoch_{epoch+1}.pt", metrics)
    
    logger.info("Training complete!")
