"""Data preparation script for creating training datasets"""

import argparse
import logging
from pathlib import Path
import numpy as np
from typing import Tuple
import yaml

from src.dance_extractor import DanceFeatureExtractor
from src.music_encoder import MusicTokenizer
from src.utils import normalize_features, create_dance_music_datapoint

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
    # This ensures we don't extrapolate beyond the given data
    target_length = min(len_dance, len_music)
    
    dance_aligned = dance_features[:target_length]
    music_aligned = music_tokens[:target_length]
    
    logger.info(f"  Aligned to length {target_length} (dance {len_dance}, music {len_music})")
    
    return dance_aligned, music_aligned


def prepare_dataset(
    video_dir: str,
    music_dir: str,
    output_dir: str,
    config_path: str = 'configs/default.yaml'
):
    """
    Prepare training dataset from video and music files.
    
    Args:
        video_dir: Directory with dance videos
        music_dir: Directory with corresponding MIDI files
        output_dir: Output directory for processed data
        config_path: Path to config file
    """
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Setup paths
    video_path = Path(video_dir)
    music_path = Path(music_dir)
    output_path = Path(output_dir)
    
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / 'train').mkdir(exist_ok=True)
    (output_path / 'val').mkdir(exist_ok=True)
    (output_path / 'test').mkdir(exist_ok=True)
    
    # Initialize processors
    dance_extractor = DanceFeatureExtractor(fps=config.get('fps', 30))
    music_tokenizer = MusicTokenizer(vocab_size=config['vocab_size'])
    
    # Find video files (support more formats)
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.flv']
    video_files = []
    for ext in video_extensions:
        video_files.extend(video_path.glob(ext))
    
    logger.info(f"Found {len(video_files)} video files")
    
    if len(video_files) == 0:
        logger.error(f"No video files found in {video_dir}")
        logger.error("Supported formats: .mp4, .avi, .mov, .mkv, .flv")
        return
    
    # Process each video
    processed_count = 0
    skipped_count = 0
    errors = []
    
    for idx, video_file in enumerate(video_files):
        try:
            # Find corresponding music file
            music_file = music_path / f"{video_file.stem}.mid"
            
            if not music_file.exists():
                logger.warning(f"No MIDI found for {video_file.name}, skipping")
                skipped_count += 1
                continue
            
            logger.info(f"\nProcessing [{idx+1}/{len(video_files)}] {video_file.name}")
            
            # Extract dance features
            logger.info(f"  Extracting pose...")
            pose_sequence, frames = dance_extractor.extract_pose_sequence(str(video_file))
            logger.info(f"  Extracted {len(pose_sequence)} frames")
            
            dance_features = dance_extractor.compute_motion_features(pose_sequence)
            logger.info(f"  Computed features: {dance_features.shape}")
            
            # Normalize features
            normalized_features, stats = normalize_features(dance_features)
            
            # Tokenize music
            logger.info(f"  Tokenizing music...")
            music_tokens = music_tokenizer.midi_to_tokens(str(music_file))
            logger.info(f"  Got {len(music_tokens)} music tokens")
            
            # Align lengths
            dance_aligned, music_aligned = align_sequences(normalized_features, music_tokens)
            
            # Skip if alignment resulted in too short sequence
            if len(dance_aligned) < 10:
                logger.warning(f"  Sequence too short after alignment ({len(dance_aligned)}), skipping")
                skipped_count += 1
                continue
            
            # Determine split
            rand = np.random.random()
            if rand < 0.8:
                split = 'train'
            elif rand < 0.9:
                split = 'val'
            else:
                split = 'test'
            
            # Save datapoint
            output_file = output_path / split / f"{video_file.stem}.npz"
            np.savez(
                output_file,
                dance_features=dance_aligned,
                music_tokens=music_aligned,
                original_stats=stats
            )
            
            logger.info(f"  ✓ Saved to {split}/: dance {dance_aligned.shape}, music {len(music_aligned)}")
            processed_count += 1
            
        except Exception as e:
            logger.error(f"Error processing {video_file}: {e}")
            errors.append((str(video_file), str(e)))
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Prepare dance-music dataset")
    parser.add_argument('--video-dir', type=str, default='data/raw/videos', 
                       help='Directory with dance videos')
    parser.add_argument('--music-dir', type=str, default='data/raw/music',
                       help='Directory with MIDI files')
    parser.add_argument('--output-dir', type=str, default='data/processed',
                       help='Output directory for processed data')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Config file path')
    
    args = parser.parse_args()
    
    prepare_dataset(
        args.video_dir,
        args.music_dir,
        args.output_dir,
        args.config
    )
