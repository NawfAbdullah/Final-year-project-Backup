"""Debug script to identify training issue"""
from pathlib import Path
from src.trainer import DanceMusicDataset
import yaml
import torch
from torch.utils.data import DataLoader

# Load config
with open('configs/default.yaml') as f:
    config = yaml.safe_load(f)

# Create dataset
print("Loading dataset...")
dataset = DanceMusicDataset(
    'data/processed',
    max_dance_length=config['max_dance_length'],
    max_music_length=config['max_music_length'],
    split='train'
)

print(f'Dataset length: {len(dataset)}')
print(f'File list length: {len(dataset.file_list)}')
print(f'First file: {dataset.file_list[0] if dataset.file_list else None}')

# Try to load first item
if len(dataset) > 0:
    try:
        print("\nLoading first item...")
        item = dataset[0]
        print(f'Item loaded successfully')
        print(f'Dance shape: {item["dance_features"].shape}')
        print(f'Music shape: {item["music_tokens"].shape}')
    except Exception as e:
        print(f'Error loading item: {e}')
        import traceback
        traceback.print_exc()

# Test dataloader
print("\nTesting DataLoader...")
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)
print(f'DataLoader length: {len(loader)}')

try:
    print("Getting first batch...")
    for i, batch in enumerate(loader):
        print(f'Batch {i}: dance shape {batch["dance_features"].shape}, music shape {batch["music_tokens"].shape}')
        if i >= 0:  # Just show first batch
            break
    print("DataLoader works!")
except Exception as e:
    print(f'Error with DataLoader: {e}')
    import traceback
    traceback.print_exc()
