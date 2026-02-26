"""Debug script to identify training issue"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from torch.utils.data import DataLoader
import yaml
from src.trainer import DanceMusicDataset
from src.music_generator import DanceToMusicModel

print("Step 1: Loading config...")
with open("configs/default.yaml") as f:
    config = yaml.safe_load(f)
print(f"✓ Config loaded")

print("\nStep 2: Creating dataset...")
dataset = DanceMusicDataset(
    "data/processed",
    max_dance_length=config['max_dance_length'],
    max_music_length=config['max_music_length'],
    split='train'
)
print(f"✓ Dataset created with {len(dataset)} samples")

print("\nStep 3: Testing single item load...")
try:
    item = dataset[0]
    print(f"✓ Item 0 loaded")
    print(f"  - Dance features shape: {item['dance_features'].shape}")
    print(f"  - Music tokens shape: {item['music_tokens'].shape}")
except Exception as e:
    print(f"✗ Error loading item 0: {e}")
    import traceback
    traceback.print_exc()

print("\nStep 4: Creating DataLoader...")
try:
    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )
    print(f"✓ DataLoader created")
except Exception as e:
    print(f"✗ Error creating DataLoader: {e}")
    import traceback
    traceback.print_exc()

print("\nStep 5: Iterating first batch...")
try:
    for i, batch in enumerate(loader):
        print(f"✓ Batch {i} loaded")
        print(f"  - Dance features shape: {batch['dance_features'].shape}")
        print(f"  - Music tokens shape: {batch['music_tokens'].shape}")
        if i == 0:
            break
except Exception as e:
    print(f"✗ Error iterating DataLoader: {e}")
    import traceback
    traceback.print_exc()

print("\nStep 6: Creating model...")
device = torch.device('cpu')
try:
    model = DanceToMusicModel(
        dance_feature_dim=config['dance_feature_dim'],
        vocab_size=config['vocab_size'],
        condition_dim=config['condition_dim'],
        num_layers=config.get('num_layers', 4),
        num_heads=config.get('num_heads', 8),
        hidden_dim=config.get('hidden_dim', 512)
    ).to(device)
    print(f"✓ Model created")
except Exception as e:
    print(f"✗ Error creating model: {e}")
    import traceback
    traceback.print_exc()

print("\nStep 7: Forward pass...")
try:
    for batch in loader:
        dance_features = batch['dance_features'].to(device)
        music_tokens = batch['music_tokens'].to(device)
        print(f"  Dance features to device: {dance_features.shape}")
        print(f"  Music tokens to device: {music_tokens.shape}")
        
        logits = model(dance_features, music_tokens)
        print(f"✓ Forward pass successful")
        print(f"  - Logits shape: {logits.shape}")
        break
except Exception as e:
    print(f"✗ Error in forward pass: {e}")
    import traceback
    traceback.print_exc()

print("\n✅ Debug complete!")
