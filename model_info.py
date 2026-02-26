#!/usr/bin/env python
"""
Utility to inspect available trained models and checkpoints.

Usage:
    python model_info.py                 # List all available models
    python model_info.py best_model.pt  # Show info about specific model
"""

import sys
import torch
from pathlib import Path
from datetime import datetime
import argparse

def get_file_size_mb(file_path):
    """Get file size in MB"""
    return file_path.stat().st_size / (1024 * 1024)

def get_file_age(file_path):
    """Get file age in hours"""
    import time
    mod_time = file_path.stat().st_mtime
    now = time.time()
    age_seconds = now - mod_time
    return age_seconds / 3600

def inspect_checkpoint(checkpoint_path):
    """Inspect a single checkpoint file"""
    path = Path(checkpoint_path)
    
    if not path.exists():
        print(f"❌ File not found: {path}")
        return False
    
    try:
        # Load checkpoint
        checkpoint = torch.load(path, map_location='cpu')
        
        print(f"\n📦 Checkpoint: {path.name}")
        print("=" * 60)
        
        # Basic info
        size_mb = get_file_size_mb(path)
        age_hours = get_file_age(path)
        
        # Format age
        if age_hours < 1:
            age_str = f"{int(age_hours*60)} minutes ago"
        elif age_hours < 24:
            age_str = f"{int(age_hours)} hours ago"
        else:
            age_str = f"{int(age_hours/24)} days ago"
        
        print(f"File size:       {size_mb:.1f} MB")
        print(f"Last modified:   {age_str}")
        print(f"Modified date:   {datetime.fromtimestamp(path.stat().st_mtime)}")
        
        # Checkpoint contents
        print(f"\nCheckpoint keys: {list(checkpoint.keys())}")
        
        # Model state dict info
        if 'model_state_dict' in checkpoint:
            model_state = checkpoint['model_state_dict']
            num_params = sum(p.numel() for p in model_state.values())
            print(f"\nModel Parameters:")
            print(f"  Total params:    {num_params:,}")
            print(f"  Layers:          {len(model_state)}")
            print(f"  Layer names:     {list(model_state.keys())[:5]}...")
        
        # Training info
        if 'epoch' in checkpoint:
            print(f"\nTraining Info:")
            print(f"  Epoch:           {checkpoint['epoch']}")
        
        if 'loss' in checkpoint:
            print(f"  Loss:            {checkpoint['loss']:.4f}")
        
        if 'val_loss' in checkpoint:
            print(f"  Validation loss: {checkpoint['val_loss']:.4f}")
        
        # Optimizer info
        if 'optimizer_state_dict' in checkpoint:
            print(f"  Optimizer saved: Yes")
        
        print("\n" + "=" * 60)
        return True
        
    except Exception as e:
        print(f"❌ Error inspecting checkpoint: {e}")
        return False


def list_all_checkpoints():
    """List all available checkpoints"""
    checkpoints_dir = Path("checkpoints")
    
    if not checkpoints_dir.exists():
        print("❌ Checkpoints directory not found!")
        return
    
    checkpoint_files = sorted(checkpoints_dir.glob("*.pt"))
    
    if not checkpoint_files:
        print("⚠️  No checkpoint files found in checkpoints/")
        return
    
    print(f"\n📂 Available Checkpoints ({len(checkpoint_files)} files)")
    print("=" * 80)
    print(f"{'Filename':<30} {'Size (MB)':<12} {'Modified':<20} {'Type':<10}")
    print("-" * 80)
    
    for checkpoint in checkpoint_files:
        size_mb = get_file_size_mb(checkpoint)
        age_hours = get_file_age(checkpoint)
        
        # Determine checkpoint type
        if "best" in checkpoint.name:
            checkpoint_type = "BEST"
        elif "epoch" in checkpoint.name:
            checkpoint_type = "EPOCH"
        else:
            checkpoint_type = "OTHER"
        
        # Format age
        if age_hours < 1:
            age_str = f"{int(age_hours*60)}m ago"
        elif age_hours < 24:
            age_str = f"{int(age_hours)}h ago"
        else:
            age_str = f"{int(age_hours/24)}d ago"
        
        print(f"{checkpoint.name:<30} {size_mb:<12.1f} {age_str:<20} {checkpoint_type:<10}")
    
    print("=" * 80)
    print("\n💡 Tips:")
    print("  - Use 'best_model.pt' for general/balanced generation")
    print("  - Use 'epoch_XX.pt' to try different training stages")
    print("  - Earlier epochs (5-15) = more general")
    print("  - Later epochs (40-50) = more specialized")
    print("  - Run with: python generate_music_from_video.py video.mp4 --model checkpoints/epoch_XX.pt")


def main():
    parser = argparse.ArgumentParser(
        description="Inspect trained model checkpoints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python model_info.py                              # List all checkpoints
  python model_info.py best_model.pt               # Details about best model
  python model_info.py checkpoints/epoch_25.pt    # Details about specific epoch
        """
    )
    
    parser.add_argument(
        "checkpoint",
        nargs="?",
        default=None,
        type=str,
        help="Checkpoint file to inspect (optional)"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed layer information"
    )
    
    args = parser.parse_args()
    
    if args.checkpoint:
        # Inspect specific checkpoint
        inspect_checkpoint(args.checkpoint)
    else:
        # List all checkpoints
        list_all_checkpoints()


if __name__ == "__main__":
    main()
