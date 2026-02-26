"""Prepare training dataset from pre-extracted 3D keypoints"""

import argparse
import logging
from pathlib import Path
import numpy as np
import pickle
from typing import Tuple, Optional
import yaml

from src.dance_extractor import DanceFeatureExtractor
from src.music_encoder import MusicTokenizer
from src.utils import normalize_features

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def align_sequences(dance_features: np.ndarray, music_tokens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Align dance and music sequences to same length.
    
    Strategy:
    1. If music is shorter: Use only the corresponding dance portion
    2. If dance is shorter: Interpolate/repeat dance to match music length
    
    Args:
        dance_features: (T1, 199) dance feature sequence
        music_tokens: (T2,) music token sequence
    
    Returns:
        Aligned (dance_features, music_tokens) both of length max(T1, T2)
    """
    len_dance = len(dance_features)
    len_music = len(music_tokens)
    
    if len_dance == len_music:
        return dance_features, music_tokens
    
    # Use shorter length as target (conservative approach)
    target_length = min(len_dance, len_music)
    
    dance_aligned = dance_features[:target_length]
    music_aligned = music_tokens[:target_length]
    
    logger.info(f"  Aligned to length {target_length} (dance {len_dance}, music {len_music})")
    
    return dance_aligned, music_aligned


def load_keypoints_pkl(pkl_path: str) -> Tuple[np.ndarray, Optional[str], Optional[str]]:
    """
    Load 3D keypoints from pickle file.
    
    Args:
        pkl_path: Path to pickle file
        
    Returns:
        Tuple of (keypoints_3d, genre, music_id)
    """
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        keypoints_3d = data.get('keypoints3d')
        genre = data.get('genre', 'unknown')
        music_id = data.get('music_id', Path(pkl_path).stem)
        
        if keypoints_3d is None:
            raise ValueError(f"No 'keypoints3d' key in {pkl_path}")
        
        return keypoints_3d, genre, music_id
    
    except Exception as e:
        logger.error(f"Error loading {pkl_path}: {e}")
        raise


def find_music_file(music_id: str, music_dir: Path) -> Optional[str]:
    """
    Find MIDI file for the given music_id.
    
    Args:
        music_id: Music identifier
        music_dir: Directory to search for MIDI files
        
    Returns:
        Path to MIDI file or None if not found
    """
    # Try exact match
    for midi_file in music_dir.glob(f"{music_id}.mid"):
        return str(midi_file)
    
    # Try with stem match
    for midi_file in music_dir.glob("*.mid"):
        if music_id in midi_file.stem:
            return str(midi_file)
    
    return None


def prepare_dataset_from_keypoints(
    keypoints_dir: str,
    music_dir: str,
    output_dir: str,
    config_path: str = 'configs/default.yaml',
    test_split: float = 0.1,
    val_split: float = 0.1
):
    """
    Prepare training dataset from pre-extracted 3D keypoints.
    
    Args:
        keypoints_dir: Directory with .pkl files containing 3D keypoints
        music_dir: Directory with corresponding MIDI files
        output_dir: Output directory for processed data
        config_path: Path to config file
        test_split: Fraction of data for test set
        val_split: Fraction of data for validation set
    """
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Setup paths
    keypoints_path = Path(keypoints_dir)
    music_path = Path(music_dir)
    output_path = Path(output_dir)
    
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / 'train').mkdir(exist_ok=True)
    (output_path / 'val').mkdir(exist_ok=True)
    (output_path / 'test').mkdir(exist_ok=True)
    
    # Initialize processors
    dance_extractor = DanceFeatureExtractor(fps=config.get('fps', 30))
    music_tokenizer = MusicTokenizer(vocab_size=config['vocab_size'])
    
    # Find keypoint files
    kbd_files = sorted(keypoints_path.glob("*.pkl"))
    logger.info(f"Found {len(kbd_files)} keypoint files")
    
    if len(kbd_files) == 0:
        logger.error(f"No .pkl files found in {keypoints_dir}")
        return
    
    # Process each keypoint file
    processed_count = 0
    skipped_count = 0
    errors = []
    
    for idx, kbd_file in enumerate(kbd_files):
        try:
            logger.info(f"\nProcessing [{idx+1}/{len(kbd_files)}] {kbd_file.name}")
            
            # Load keypoints
            keypoints_3d, genre, music_id = load_keypoints_pkl(str(kbd_file))
            logger.info(f"  Loaded keypoints shape: {keypoints_3d.shape}, genre: {genre}")
            
            # Find corresponding music file
            music_file = find_music_file(music_id, music_path)
            
            if music_file is None:
                logger.warning(f"  No MIDI found for music_id '{music_id}', skipping")
                skipped_count += 1
                continue
            
            # Compute motion features from keypoints
            logger.info(f"  Computing motion features...")
            dance_features = dance_extractor.compute_motion_features(keypoints_3d)
            logger.info(f"  Computed features: {dance_features.shape}")
            
            # Normalize features
            normalized_features, stats = normalize_features(dance_features)
            
            # Tokenize music
            logger.info(f"  Tokenizing music...")
            music_tokens = music_tokenizer.midi_to_tokens(music_file)
            logger.info(f"  Got {len(music_tokens)} music tokens")
            
            # Align lengths
            dance_aligned, music_aligned = align_sequences(normalized_features, music_tokens)
            
            # Skip if alignment resulted in too short sequence
            if len(dance_aligned) < 10:
                logger.warning(f"  Sequence too short after alignment ({len(dance_aligned)}), skipping")
                skipped_count += 1
                continue
            
            # Determine split based on percentage
            rand = np.random.random()
            if rand < (1 - test_split - val_split):
                split = 'train'
            elif rand < (1 - test_split):
                split = 'val'
            else:
                split = 'test'
            
            # Save datapoint
            file_stem = kbd_file.stem
            output_file = output_path / split / f"{file_stem}.npz"
            np.savez(
                output_file,
                dance_features=dance_aligned,
                music_tokens=music_aligned,
                original_stats=stats,
                genre=genre,
                music_id=music_id
            )
            
            logger.info(f"  ✓ Saved to {split}/: dance {dance_aligned.shape}, music {len(music_aligned)}")
            processed_count += 1
            
        except Exception as e:
            logger.error(f"Error processing {kbd_file}: {e}")
            errors.append((kbd_file.name, str(e)))
            continue
    
    logger.info(f"\n" + "="*60)
    logger.info(f"Dataset preparation complete!")
    logger.info(f"="*60)
    logger.info(f"Successfully processed: {processed_count} files")
    logger.info(f"Skipped (no matching MIDI): {skipped_count} files")
    
    if errors:
        logger.warning(f"\nErrors ({len(errors)}):")
        for file, error in errors:
            logger.warning(f"  {file}: {error}")
    
    logger.info(f"Output directory: {output_path}")
    
    # Create split files
    for split in ['train', 'val', 'test']:
        split_files = list((output_path / split).glob("*.npz"))
        with open(output_path / f"{split}_files.txt", 'w') as f:
            for file in sorted(split_files):
                f.write(f"{file.stem}\n")
        logger.info(f"{split.capitalize()} split: {len(split_files)} samples")
    
    # Create metadata
    try:
        import json
        metadata = {
            'total_processed': processed_count,
            'total_skipped': skipped_count,
            'keypoints_dir': str(keypoints_path.absolute()),
            'music_dir': str(music_path.absolute()),
            'config': config_path
        }
        with open(output_path / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Metadata saved to metadata.json")
    except Exception as e:
        logger.warning(f"Failed to save metadata: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Prepare dataset from pre-extracted 3D keypoints")
    parser.add_argument(
        '--keypoints-dir', 
        type=str, 
        default='data/keypoints3d',
        help='Directory with pre-extracted 3D keypoints (.pkl files)'
    )
    parser.add_argument(
        '--music-dir', 
        type=str, 
        default='data/raw/music',
        help='Directory with MIDI files'
    )
    parser.add_argument(
        '--output-dir', 
        type=str, 
        default='data/processed',
        help='Output directory for processed data'
    )
    parser.add_argument(
        '--config', 
        type=str, 
        default='configs/default.yaml',
        help='Config file path'
    )
    parser.add_argument(
        '--test-split',
        type=float,
        default=0.1,
        help='Fraction of data for test set'
    )
    parser.add_argument(
        '--val-split',
        type=float,
        default=0.1,
        help='Fraction of data for validation set'
    )
    
    args = parser.parse_args()
    
    prepare_dataset_from_keypoints(
        args.keypoints_dir,
        args.music_dir,
        args.output_dir,
        args.config,
        args.test_split,
        args.val_split
    )
