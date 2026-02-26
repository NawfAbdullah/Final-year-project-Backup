"""Training monitoring utilities and utilities"""

import logging
import time
from pathlib import Path


def create_training_config_for_hardware():
    """Interactive config creator based on available hardware"""
    import torch
    import yaml
    
    logger = logging.getLogger(__name__)
    logger.info("\n" + "="*60)
    logger.info("Training Configuration Assistant")
    logger.info("="*60)
    
    # Detect hardware
    logger.info(f"\nSystem Information:")
    logger.info(f"  PyTorch available: {torch.__version__}")
    logger.info(f"  CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"  GPU Memory: {torch.cuda.mem_get_info()[1] / 1e9:.1f} GB")
        device = "cuda"
    else:
        logger.info(f"  Using CPU (slower)")
        device = "cpu"
    
    # Get dataset info
    data_dir = Path('data/processed')
    if data_dir.exists():
        train_samples = len(list((data_dir / 'train').glob('*.npz')))
        val_samples = len(list((data_dir / 'val').glob('*.npz')))
        test_samples = len(list((data_dir / 'test').glob('*.npz')))
        
        logger.info(f"\nDataset Information:")
        logger.info(f"  Training samples: {train_samples}")
        logger.info(f"  Validation samples: {val_samples}")
        logger.info(f"  Test samples: {test_samples}")
    
    # Recommend configuration
    logger.info(f"\nRecommended Configuration:")
    
    if device == "cuda":
        config = {
            'batch_size': 16,
            'num_epochs': 50,
            'learning_rate': 1e-3,
            'note': 'GPU configuration (good performance)'
        }
    else:
        config = {
            'batch_size': 4,
            'num_epochs': 30,
            'learning_rate': 5e-4,
            'note': 'CPU configuration (slower, but works)'
        }
    
    logger.info(f"  Batch Size: {config['batch_size']}")
    logger.info(f"  Num Epochs: {config['num_epochs']}")
    logger.info(f"  Learning Rate: {config['learning_rate']}")
    logger.info(f"  Note: {config['note']}")
    
    # Training time estimate
    if train_samples > 0:
        avg_samples_per_sec = 10 if device == "cuda" else 1
        total_steps = train_samples * config['num_epochs'] // config['batch_size']
        est_time_hours = total_steps / avg_samples_per_sec / 3600
        
        logger.info(f"\nEstimated Training Time:")
        logger.info(f"  Approximately {est_time_hours:.1f} hours ({est_time_hours/24:.1f} days)")
    
    logger.info("\n" + "="*60)
    logger.info("To apply these settings, edit configs/default.yaml")
    logger.info("="*60 + "\n")
    
    return config
    

def estimate_training_time(num_samples, num_epochs, batch_size, device='cuda'):
    """Estimate training time"""
    samples_per_sec = 20 if device == 'cuda' else 2  # rough estimates
    
    total_batches = (num_samples * num_epochs) // batch_size
    total_seconds = total_batches / samples_per_sec
    
    hours = total_seconds / 3600
    days = hours / 24
    
    return {
        'seconds': total_seconds,
        'hours': hours,
        'days': days
    }


def log_training_progress(epoch, total_epochs, train_loss, val_loss, learning_rate, elapsed_time):
    """Log training progress with nice formatting"""
    logger = logging.getLogger(__name__)
    
    progress = (epoch + 1) / total_epochs
    bar_length = 40
    filled = int(bar_length * progress)
    bar = '█' * filled + '░' * (bar_length - filled)
    
    # Estimate remaining time
    if epoch > 0:
        avg_time_per_epoch = elapsed_time / (epoch + 1)
        remaining_time = avg_time_per_epoch * (total_epochs - epoch - 1)
        remaining_str = f", ETA: {remaining_time/60:.1f}m"
    else:
        remaining_str = ""
    
    logger.info(f"\nEpoch {epoch+1:3d}/{total_epochs} [{bar}] {progress*100:5.1f}%{remaining_str}")
    logger.info(f"  ├─ Train Loss: {train_loss:.4f}")
    logger.info(f"  ├─ Val Loss:   {val_loss:.4f}")
    logger.info(f"  └─ Learning Rate: {learning_rate:.2e}")
    

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    create_training_config_for_hardware()
