#!/usr/bin/env python
"""
Prepare new dataset from keypoints and audio files
Matches keypoint files with MIDI files based on the music identifier in the filename
"""

import os
import sys
import pickle
import numpy as np
import re
from pathlib import Path
from tqdm import tqdm
import logging
from typing import Optional, Tuple
import json

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))

from src.dance_extractor import DanceFeatureExtractor
from src.music_encoder import MusicTokenizer
from src.utils import normalize_features


def extract_music_id(filename: str) -> Optional[str]:
    """
    Extract music ID from filename like gBR_sFM_c01_d04_mBR0_ch01.pkl
    Returns: mBR0 (the part after 'm')
    """
    # Match pattern: mXXX (music identifier)
    match = re.search(r'(m[A-Z0-9]+)', filename)
    if match:
        return match.group(1)
    return None


def find_midi_file(music_id: str, music_dir: Path) -> Optional[Path]:
    """Find MIDI file matching the music ID"""
    midi_file = music_dir / f"{music_id}.mid"
    if midi_file.exists():
        return midi_file
    
    # Also try .midi extension
    midi_file = music_dir / f"{music_id}.midi"
    if midi_file.exists():
        return midi_file
    
    return None


def load_keypoints(pkl_path: Path) -> Optional[np.ndarray]:
    """Load keypoints from pickle file"""
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        # Handle different pickle formats
        if isinstance(data, dict):
            # Try different possible keys
            for key in ['keypoints3d', 'keypoints', 'features', 'pose']:
                if key in data:
                    features = data[key]
                    logger.info(f"  Loaded from key '{key}'")
                    break
            else:
                logger.warning(f"  No recognized keypoint key in pickle")
                return None
        elif isinstance(data, np.ndarray):
            features = data
        else:
            logger.warning(f"  Unknown data type: {type(data)}")
            return None
        
        return features
    
    except Exception as e:
        logger.warning(f"  Error loading {pkl_path.name}: {e}")
        return None


def process_pair(
    keypoints_path: Path,
    midi_path: Path,
    dance_extractor: DanceFeatureExtractor,
    music_tokenizer: MusicTokenizer,
    output_dir: Path,
    split: str
) -> bool:
    """Process a keypoints-midi pair and save as NPZ"""
    
    base_name = keypoints_path.stem
    logger.info(f"Processing: {base_name} → {split}")
    
    try:
        # Load and process keypoints
        keypoints_3d = load_keypoints(keypoints_path)
        if keypoints_3d is None:
            return False
        
        logger.info(f"  Keypoints shape: {keypoints_3d.shape}")
        
        # Compute motion features
        dance_features = dance_extractor.compute_motion_features(keypoints_3d)
        logger.info(f"  Computed dance features: {dance_features.shape}")
        
        # Normalize features
        normalized_features, stats = normalize_features(dance_features)
        
        # Load and tokenize MIDI
        music_tokens = music_tokenizer.midi_to_tokens(str(midi_path))
        logger.info(f"  Music tokens: {len(music_tokens)}")
        
        # Align lengths - use minimum length
        min_len = min(len(normalized_features), len(music_tokens))
        if min_len < 10:
            logger.warning(f"  Sequence too short after alignment ({min_len})")
            return False
        
        dance_aligned = normalized_features[:min_len]
        music_aligned = music_tokens[:min_len]
        
        # Save as NPZ
        output_path = output_dir / f"{base_name}.npz"
        np.savez(
            output_path,
            dance_features=dance_aligned,
            music_tokens=music_aligned,
            original_stats=stats
        )
        
        logger.info(f"  ✓ Saved: dance {dance_aligned.shape}, music {len(music_aligned)}")
        return True
    
    except Exception as e:
        logger.error(f"  ✗ Error: {e}")
        return False


def main():
    # Paths
    keypoints_dir = Path("data/raw/keypoints")
    music_dir = Path("data/raw/music")
    processed_dir = Path("data/processed")
    
    # Create output dirs
    for split in ["train", "val", "test"]:
        (processed_dir / split).mkdir(parents=True, exist_ok=True)
    
    # Find keypoint files
    keypoint_files = sorted(keypoints_dir.glob("*.pkl"))
    logger.info(f"Found {len(keypoint_files)} keypoint files")
    
    if not keypoint_files:
        logger.error("No keypoint files found!")
        return
    
    # Initialize processors
    dance_extractor = DanceFeatureExtractor()
    music_tokenizer = MusicTokenizer()
    
    # Process each keypoint file
    processed_count = 0
    skipped_count = 0
    paired_count = 0
    
    for i, keypoints_path in enumerate(tqdm(keypoint_files, desc="Processing")):
        # Extract music ID from filename
        music_id = extract_music_id(keypoints_path.name)
        if not music_id:
            logger.warning(f"Could not extract music ID from {keypoints_path.name}")
            skipped_count += 1
            continue
        
        # Find matching MIDI file
        midi_path = find_midi_file(music_id, music_dir)
        if not midi_path:
            logger.warning(f"No MIDI found for {music_id}")
            skipped_count += 1
            continue
        
        paired_count += 1
        
        # Determine split (80% train, 10% val, 10% test based on index)
        if i < len(keypoint_files) * 0.8:
            split = "train"
        elif i < len(keypoint_files) * 0.9:
            split = "val"
        else:
            split = "test"
        
        output_dir = processed_dir / split
        
        # Process pair
        if process_pair(keypoints_path, midi_path, dance_extractor, music_tokenizer, output_dir, split):
            processed_count += 1
        else:
            skipped_count += 1
    
    # Stats
    logger.info("\n" + "="*60)
    logger.info("Processing complete!")
    logger.info("="*60)
    logger.info(f"Keypoint files found: {len(keypoint_files)}")
    logger.info(f"Files with matching MIDI: {paired_count}")
    logger.info(f"Successfully processed: {processed_count}")
    logger.info(f"Skipped: {skipped_count}")
    
    # Create split files list
    for split in ['train', 'val', 'test']:
        split_files = list((processed_dir / split).glob("*.npz"))
        with open(processed_dir / f"{split}_files.txt", 'w') as f:
            for file in sorted(split_files):
                f.write(f"{file.stem}\n")
        logger.info(f"{split.capitalize()}: {len(split_files)} samples")
    
    # Update metadata
    try:
        metadata = {
            'total_processed': processed_count,
            'total_skipped': skipped_count,
            'keypoints_dir': str(keypoints_dir.absolute()),
            'music_dir': str(music_dir.absolute()),
            'timestamp': str(Path.ctime(Path.cwd()))
        }
        with open(processed_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info("Metadata saved")
    except Exception as e:
        logger.warning(f"Failed to save metadata: {e}")


if __name__ == "__main__":
    main()
