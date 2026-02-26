"""Debug script to test train_epoch with detailed output"""
from pathlib import Path
from src.trainer import DanceMusicDataset, Trainer
from src.music_generator import DanceToMusicModel
import yaml
import torch
from torch.utils.data import DataLoader
import sys

# Load config
print("Loading config...", flush=True)
with open('configs/default.yaml') as f:
    config = yaml.safe_load(f)

# Create dataset and loader
print("Loading dataset...", flush=True)
dataset = DanceMusicDataset(
    'data/processed',
    max_dance_length=config['max_dance_length'],
    max_music_length=config['max_music_length'],
    split='train'
)

loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)
print(f"DataLoader has {len(loader)} batches", flush=True)

# Create model
print("Creating model...", flush=True)
device = torch.device('cpu')
model = DanceToMusicModel(
    dance_feature_dim=config['dance_feature_dim'],
    vocab_size=config['vocab_size'],
    condition_dim=config['condition_dim'],
    num_layers=config.get('num_layers', 4),
    num_heads=config.get('num_heads', 8),
    hidden_dim=config.get('hidden_dim', 512)
).to(device)

print(f"Model created. Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

# Create trainer
print("Creating trainer...", flush=True)
trainer = Trainer(
    model=model,
    device=device,
    learning_rate=0.001,
    weight_decay=config.get('weight_decay', 1e-4),
    warmup_steps=config.get('warmup_steps', 1000)
)

# Try to train one epoch with detailed output
print("\nStarting train_epoch...", flush=True)

try:
    # Manually iterate the train loop to debug
    model.train()
    total_loss = 0
    num_batches = 0
    
    for batch_idx, batch in enumerate(loader):
        print(f"Processing batch {batch_idx + 1}/{len(loader)}...", flush=True)
        
        dance_features = batch['dance_features'].to(device)
        music_tokens = batch['music_tokens'].to(device)
        
        print(f"  Input shapes: dance {dance_features.shape}, music {music_tokens.shape}", flush=True)
        
        # Forward pass
        print(f"  Running forward pass...", flush=True)
        logits = model(dance_features, music_tokens)
        print(f"  Output shape: {logits.shape}", flush=True)
        
        # Loss computation
        print(f"  Computing loss...", flush=True)
        loss = trainer.criterion(
            logits.view(-1, logits.size(-1)),
            music_tokens.view(-1)
        )
        print(f"  Loss: {loss.item():.4f}", flush=True)
        
        # Backward pass
        print(f"  Backward pass...", flush=True)
        trainer.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        trainer.optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        trainer.current_step += 1
        
        print(f"  Batch {batch_idx + 1} complete", flush=True)
    
    avg_loss = total_loss / num_batches
    print(f"\nTrain epoch completed!")
    print(f"Average loss: {avg_loss:.4f}")
    
except Exception as e:
    print(f"\nERROR: {e}", flush=True)
    import traceback
    traceback.print_exc()
