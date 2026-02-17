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
    
    # Find video files
    video_files = list(video_path.glob("*.mp4")) + list(video_path.glob("*.avi"))
    logger.info(f"Found {len(video_files)} video files")
    
    # Process each video
    processed_count = 0
    for idx, video_file in enumerate(video_files):
        try:
            # Find corresponding music file
            music_file = music_path / f"{video_file.stem}.mid"
            
            if not music_file.exists():
                logger.warning(f"No MIDI found for {video_file.name}, skipping")
                continue
            
            logger.info(f"Processing [{idx+1}/{len(video_files)}] {video_file.name}")
            
            # Extract dance features
            pose_sequence, _ = dance_extractor.extract_pose_sequence(str(video_file))
            dance_features = dance_extractor.compute_motion_features(pose_sequence)
            
            # Normalize features
            normalized_features, stats = normalize_features(dance_features)
            
            # Tokenize music
            music_tokens = music_tokenizer.midi_to_tokens(str(music_file))
            
            # Align lengths (simple): repeat or truncate music to match dance
            target_length = len(music_tokens)
            if len(dance_features) < target_length:
                # Repeat dance features
                repeats = (target_length // len(dance_features)) + 1
                dance_features = np.tile(dance_features, (repeats, 1))[:target_length]
                normalized_features = np.tile(normalized_features, (repeats, 1))[:target_length]
            else:
                # Truncate
                dance_features = dance_features[:target_length]
                normalized_features = normalized_features[:target_length]
                music_tokens = music_tokens[:target_length]
            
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
                dance_features=normalized_features,
                music_tokens=music_tokens,
                original_stats=stats
            )
            
            logger.info(f"  Saved to {split}/: dance {normalized_features.shape}, music {len(music_tokens)}")
            processed_count += 1
            
        except Exception as e:
            logger.error(f"Error processing {video_file}: {e}")
            continue
    
    logger.info(f"\nDataset preparation complete!")
    logger.info(f"Processed: {processed_count} files")
    logger.info(f"Output directory: {output_path}")
    
    # Create split files
    for split in ['train', 'val', 'test']:
        split_files = list((output_path / split).glob("*.npz"))
        with open(output_path / f"{split}_files.txt", 'w') as f:
            for file in split_files:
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
