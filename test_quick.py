"""
Quick validation script - runs one training epoch to test the full pipeline
Useful for verifying everything works before full training
"""

import sys
import torch
from torch.utils.data import DataLoader
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from src.music_generator import DanceToMusicModel
from src.trainer import DanceMusicDataset, Trainer


def quick_test():
    """Run single epoch to verify setup works"""
    
    config_path = "configs/default.yaml"
    data_dir = "data/processed"
    
    print("\n🔍 Quick Setup Verification\n")
    
    # Check files
    print("✓ Checking files...")
    if not Path(config_path).exists():
        print(f"❌ Config not found: {config_path}")
        return False
    if not Path(data_dir).exists():
        print(f"❌ Data dir not found: {data_dir}")
        print("   Run: python prepare_data.py first")
        return False
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Device: {device}")
    
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    print(f"✓ Config loaded")
    
    # Load dataset
    print("✓ Loading dataset...")
    try:
        train_dataset = DanceMusicDataset(
            data_dir,
            max_dance_length=config['max_dance_length'],
            max_music_length=config['max_music_length'],
            split='train'
        )
        if len(train_dataset) == 0:
            print("❌ No training samples found")
            return False
        print(f"  ({len(train_dataset)} samples available)")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return False
    
    # Create dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )
    print(f"✓ Dataloader created")
    
    # Create model
    print("✓ Creating model...")
    try:
        model = DanceToMusicModel(
            dance_feature_dim=config['dance_feature_dim'],
            vocab_size=config['vocab_size'],
            condition_dim=config['condition_dim'],
            num_layers=config.get('num_layers', 4),
            num_heads=config.get('num_heads', 8),
            hidden_dim=config.get('hidden_dim', 512)
        ).to(device)
        print(f"  ({sum(p.numel() for p in model.parameters()):,} parameters)")
    except Exception as e:
        print(f"❌ Error creating model: {e}")
        return False
    
    # Create trainer
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=1e-3
    )
    print(f"✓ Trainer created")
    
    # Test one batch
    print("\n🧪 Testing one training step...")
    try:
        # Get one batch
        batch = next(iter(train_loader))
        dance_features = batch['dance_features'].to(device)
        music_tokens = batch['music_tokens'].to(device)
        
        print(f"  Dance shape: {dance_features.shape}")
        print(f"  Music shape: {music_tokens.shape}")
        
        # Forward pass
        logits = model(dance_features, music_tokens)
        loss = trainer.criterion(
            logits.view(-1, logits.size(-1)),
            music_tokens.view(-1)
        )
        
        print(f"  Forward pass: ✓")
        print(f"  Loss: {loss.item():.4f}")
        
        # Backward pass
        trainer.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        trainer.optimizer.step()
        
        print(f"  Backward pass: ✓")
        
    except Exception as e:
        print(f"❌ Error in training step: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test validation
    print("\n✅ Testing validation...")
    try:
        model.eval()
        with torch.no_grad():
            batch = next(iter(train_loader))
            dance_features = batch['dance_features'].to(device)
            music_tokens = batch['music_tokens'].to(device)
            logits = model(dance_features, music_tokens)
        print(f"  Validation: ✓")
    except Exception as e:
        print(f"❌ Error in validation: {e}")
        return False
    
    print("\n" + "="*50)
    print("✅ Everything is working correctly!")
    print("="*50)
    print("\n📚 Next steps:")
    print("  1. Train: python train_simple.py")
    print("  2. Generate: python generate_simple.py your_video.mp4")
    print("\n")
    
    return True


if __name__ == "__main__":
    try:
        success = quick_test()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
