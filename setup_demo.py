"""Initialize demo model and sample data for testing"""

import torch
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_demo_model():
    """Create and save a demo/untrained model for inference testing"""
    from src.music_generator import DanceToMusicModel
    
    logger.info("Creating demo model...")
    
    model = DanceToMusicModel(
        dance_feature_dim=199,
        vocab_size=256,
        condition_dim=128,
        embedding_dim=256,
        hidden_dim=512,
        num_layers=4,
        num_heads=8
    )
    
    # Create checkpoints directory
    checkpoint_dir = Path('checkpoints')
    checkpoint_dir.mkdir(exist_ok=True)
    
    # Save model
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': None,
        'current_step': 0,
        'metrics': {'val_loss': float('inf')}
    }
    
    checkpoint_path = checkpoint_dir / 'best_model.pt'
    torch.save(checkpoint, checkpoint_path)
    
    logger.info(f"✓ Demo model saved to {checkpoint_path}")
    logger.info(f"  Model size: {sum(p.numel() for p in model.parameters()):,} parameters")
    
    return checkpoint_path


def create_sample_training_data():
    """Create sample training data for testing the training pipeline"""
    logger.info("Creating sample training data...")
    
    data_dir = Path('data/processed')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Create train/val/test directories
    for split in ['train', 'val', 'test']:
        split_dir = data_dir / split
        split_dir.mkdir(exist_ok=True)
    
    # Create sample data files
    num_samples = {
        'train': 10,
        'val': 2,
        'test': 2
    }
    
    for split, count in num_samples.items():
        split_dir = data_dir / split
        
        for i in range(count):
            # Create random dance features (T, 199)
            seq_len = np.random.randint(100, 300)
            dance_features = np.random.randn(seq_len, 199).astype(np.float32)
            
            # Create random music tokens
            music_tokens = np.random.randint(0, 256, seq_len * 2, dtype=np.int64)
            
            # Save
            output_file = split_dir / f"sample_{i:03d}.npz"
            np.savez(
                output_file,
                dance_features=dance_features,
                music_tokens=music_tokens
            )
            logger.info(f"  Created {split} sample {i+1}/{count}")
        
        # Create split file list
        split_file = data_dir / f"{split}_files.txt"
        with open(split_file, 'w') as f:
            for i in range(count):
                f.write(f"sample_{i:03d}\n")
    
    logger.info(f"✓ Sample training data created in {data_dir}")
    return data_dir


def setup_demo_environment():
    """Full setup for testing"""
    print("\n" + "="*60)
    print("Dance-to-Music Generation - Demo Setup")
    print("="*60)
    
    try:
        # Create demo model
        model_path = create_demo_model()
        
        # Create sample data
        data_dir = create_sample_training_data()
        
        print("\n" + "="*60)
        print("✓ Demo environment ready!")
        print("="*60)
        print("\nYou can now:")
        print("\n1. Test inference with a dance video:")
        print("   python generate.py your_video.mp4 --output music.mid")
        print("\n2. Train on sample data:")
        print("   python train.py --config configs/default.yaml")
        print("\n3. Explore the notebook:")
        print("   jupyter notebook notebooks/dance_to_music_example.ipynb")
        print("\n" + "="*60)
        
    except Exception as e:
        logger.error(f"Error setting up demo: {e}")
        raise


if __name__ == '__main__':
    setup_demo_environment()
