"""Debug script to test train_epoch"""
from pathlib import Path
from src.trainer import DanceMusicDataset, Trainer
from src.music_generator import DanceToMusicModel
import yaml
import torch
from torch.utils.data import DataLoader
import sys

# Load config
print("Loading config...")
with open('configs/default.yaml') as f:
    config = yaml.safe_load(f)

# Create dataset and loader
print("Loading dataset...")
dataset = DanceMusicDataset(
    'data/processed',
    max_dance_length=config['max_dance_length'],
    max_music_length=config['max_music_length'],
    split='train'
)

loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

# Create model
print("Creating model...")
device = torch.device('cpu')
model = DanceToMusicModel(
    dance_feature_dim=config['dance_feature_dim'],
    vocab_size=config['vocab_size'],
    condition_dim=config['condition_dim'],
    num_layers=config.get('num_layers', 4),
    num_heads=config.get('num_heads', 8),
    hidden_dim=config.get('hidden_dim', 512)
).to(device)

print(f"Model created. Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Create trainer
print("Creating trainer...")
trainer = Trainer(
    model=model,
    device=device,
    learning_rate=0.001,
    weight_decay=config.get('weight_decay', 1e-4),
    warmup_steps=config.get('warmup_steps', 1000)
)

# Try to train one epoch
print("\nStarting train_epoch...")
sys.stdout.flush()

try:
    metrics = trainer.train_epoch(loader)
    print(f"\nTrain epoch completed!")
    print(f"Metrics: {metrics}")
except Exception as e:
    print(f"\nERROR during train_epoch: {e}")
    import traceback
    traceback.print_exc()
