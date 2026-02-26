#!/usr/bin/env python
"""Quick test of DanceMusicDataset"""

from src.trainer import DanceMusicDataset

# Test loading
dataset = DanceMusicDataset('data/processed', split='train')
print(f'Train dataset length: {len(dataset)}')

if len(dataset) > 0:
    print(f'First few files: {dataset.file_list[:3]}')
    
    # Test loading a sample
    sample = dataset[0]
    print(f'Sample keys: {list(sample.keys())}')
    print(f'Dance shape: {sample["dance_features"].shape}')
    print(f'Music shape: {sample["music_tokens"].shape}')
else:
    print('ERROR: Dataset is empty!')
    # Debug
    from pathlib import Path
    data_dir = Path('data/processed')
    train_dir = data_dir / 'train'
    print(f'Train dir exists: {train_dir.exists()}')
    print(f'Files in train dir: {list(train_dir.glob("*.npz"))}')
