"""Verify and analyze prepared dataset"""

import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def verify_dataset(data_dir: str = 'data/processed'):
    """
    Verify prepared dataset integrity and show statistics
    
    Args:
        data_dir: Path to processed data directory
    """
    data_path = Path(data_dir)
    
    if not data_path.exists():
        logger.error(f"Data directory not found: {data_dir}")
        logger.error("Please run: python src/prepare_data.py --video-dir ... --music-dir ...")
        return
    
    logger.info("="*60)
    logger.info("Dataset Verification Report")
    logger.info("="*60)
    
    total_samples = 0
    splits_info = {}
    
    for split in ['train', 'val', 'test']:
        split_dir = data_path / split
        if not split_dir.exists():
            logger.warning(f"Split directory not found: {split_dir}")
            continue
        
        npz_files = list(split_dir.glob('*.npz'))
        n_samples = len(npz_files)
        splits_info[split] = {'count': n_samples, 'files': npz_files}
        total_samples += n_samples
        
        logger.info(f"\n{split.upper()} Split:")
        logger.info(f"  Samples: {n_samples}")
        
        if n_samples > 0:
            # Analyze first sample
            try:
                data = np.load(npz_files[0])
                dance_shape = data['dance_features'].shape
                music_shape = data['music_tokens'].shape
                
                logger.info(f"  Dance features shape: {dance_shape}")
                logger.info(f"  Music tokens shape: {music_shape}")
                
                # Stats
                dance_feat = data['dance_features']
                logger.info(f"  Dance feat range: [{dance_feat.min():.3f}, {dance_feat.max():.3f}]")
                
                music_tokens = data['music_tokens']
                unique_tokens = len(np.unique(music_tokens))
                logger.info(f"  Unique music tokens: {unique_tokens}")
                logger.info(f"  Music token range: [{music_tokens.min()}, {music_tokens.max()}]")
                
                # Check all samples in this split
                min_dance_len = float('inf')
                max_dance_len = 0
                min_music_len = float('inf')
                max_music_len = 0
                
                for npz_file in npz_files:
                    d = np.load(npz_file)
                    d_len = len(d['dance_features'])
                    m_len = len(d['music_tokens'])
                    
                    min_dance_len = min(min_dance_len, d_len)
                    max_dance_len = max(max_dance_len, d_len)
                    min_music_len = min(min_music_len, m_len)
                    max_music_len = max(max_music_len, m_len)
                
                logger.info(f"  Dance length range: [{min_dance_len}, {max_dance_len}]")
                logger.info(f"  Music length range: [{min_music_len}, {max_music_len}]")
                
            except Exception as e:
                logger.error(f"Error analyzing sample: {e}")
    
    logger.info("\n" + "="*60)
    logger.info(f"Total Samples: {total_samples}")
    
    if total_samples == 0:
        logger.error("No samples found! Dataset not prepared.")
        logger.error("Run: python src/prepare_data.py --video-dir data/raw/videos --music-dir data/raw/music")
        return
    
    # Training recommendation
    logger.info("\nTraining Recommendations:")
    train_samples = splits_info.get('train', {}).get('count', 0)
    
    if train_samples < 20:
        logger.warning("⚠ Small dataset (<20): May overfit. Consider:")
        logger.warning("  - Data augmentation")
        logger.warning("  - Reduce model size")
        logger.warning("  - Early stopping")
    elif train_samples < 100:
        logger.info("✓ Moderate dataset (20-100): Good for training")
        logger.info("  Recommended: batch_size=8, num_epochs=50")
    else:
        logger.info("✓ Large dataset (100+): Excellent for training")
        logger.info("  Recommended: batch_size=16, num_epochs=50+")
    
    logger.info("\nNext step: Run training")
    logger.info("python train.py --config configs/default.yaml")
    logger.info("="*60)


if __name__ == '__main__':
    verify_dataset()
