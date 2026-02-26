"""Prepare dance-music dataset for training"""

import os
import sys
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
import logging
import json
from typing import List, Tuple, Dict

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def find_paired_files(data_dir: Path) -> List[Tuple[Path, Path]]:
    """
    Find paired dance video and music files.
    
    Supports structures like:
    - video.mp4 + music.wav/mid
    - video/ folder containing both
    - paired/ subfolder with matching names
    """
    pairs = []
    
    # Look for common patterns
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv'}
    audio_extensions = {'.wav', '.mp3', '.mid', '.midi'}
    
    logger.info(f"Scanning {data_dir} for paired dance-music files...")
    
    for item in sorted(data_dir.rglob('*')):
        if not item.is_file():
            continue
        
        # Check if it's a video file
        if item.suffix.lower() in video_extensions:
            # Look for corresponding audio/music file
            base_name = item.stem
            parent_dir = item.parent
            
            # Try to find matching music file
            music_file = None
            for ext in audio_extensions:
                candidate = parent_dir / f"{base_name}{ext}"
                if candidate.exists():
                    music_file = candidate
                    break
            
            # Also check siblings with similar names
            if not music_file:
                for sibling in parent_dir.glob(f"{base_name}*"):
                    if sibling.suffix.lower() in audio_extensions:
                        music_file = sibling
                        break
            
            if music_file:
                pairs.append((item, music_file))
    
    logger.info(f"Found {len(pairs)} paired dance-music files")
    return pairs


def extract_dance_features(video_path: Path) -> np.ndarray:
    """Extract dance features from video"""
    from src.dance_extractor import DanceFeatureExtractor
    
    logger.info(f"Extracting features from: {video_path.name}")
    
    try:
        extractor = DanceFeatureExtractor()
        pose_seq, frames = extractor.extract_pose_sequence(str(video_path))
        
        if len(pose_seq) == 0:
            logger.warning(f"  No poses detected in {video_path.name}")
            return None
        
        features = extractor.compute_motion_features(pose_seq)
        logger.info(f"  ✓ Extracted {len(features)} frames, shape: {features.shape}")
        return features
    
    except Exception as e:
        logger.error(f"  ✗ Error extracting features: {e}")
        return None


def extract_music_tokens(music_path: Path) -> np.ndarray:
    """Extract music tokens from audio/MIDI file"""
    import pretty_midi
    from librosa import load as load_audio
    from src.music_encoder import MusicTokenizer
    
    logger.info(f"Processing music: {music_path.name}")
    
    try:
        # Handle MIDI files directly
        if music_path.suffix.lower() in {'.mid', '.midi'}:
            midi_data = pretty_midi.PrettyMIDI(str(music_path))
            
            # Convert to token sequence
            tokenizer = MusicTokenizer()
            tokens = tokenizer.midi_to_tokens(midi_data)
            
            logger.info(f"  ✓ Extracted {len(tokens)} tokens from MIDI")
            return np.array(tokens, dtype=np.int32)
        
        # Handle audio files - simple approach: extract audio features
        elif music_path.suffix.lower() in {'.wav', '.mp3'}:
            try:
                audio, sr = load_audio(str(music_path), sr=None)
                
                # Simple feature: frame-wise energy/pitch estimates
                # For now, create placeholder tokens based on audio length
                # This will be improved with proper music analysis
                
                # Use librosa features as a proxy
                import librosa
                
                # Get chroma features (pitch info)
                chroma = librosa.feature.chroma_cqt(y=audio, sr=sr)
                mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
                
                # Combine and convert to tokens (simplified)
                # Real approach: use onset detection, pitch tracking, etc.
                n_frames = chroma.shape[1]
                
                # Create simple token sequence based on features
                tokens = []
                for i in range(n_frames):
                    # Use chroma to estimate pitch (0-127)
                    pitch_idx = int(np.argmax(chroma[:, i]) * 12)
                    pitch = max(0, min(127, pitch_idx + 48))  # Map to reasonable pitch range
                    
                    # Estimate velocity from energy
                    energy = np.sqrt(np.sum(mfcc[:, i] ** 2))
                    velocity = int(max(0, min(127, energy * 100)))
                    
                    tokens.append(pitch)
                    if velocity > 0:
                        tokens.append(velocity + 128)
                
                logger.info(f"  ✓ Extracted {len(tokens)} tokens from audio")
                return np.array(tokens, dtype=np.int32)
            
            except Exception as e:
                logger.error(f"  ✗ Error processing audio: {e}")
                return None
        else:
            logger.warning(f"  Unsupported music format: {music_path.suffix}")
            return None
    
    except Exception as e:
        logger.error(f"  ✗ Error extracting music tokens: {e}")
        return None


def prepare_dataset(
    raw_data_dir: str = "data/raw",
    output_dir: str = "data/prepared",
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1
):
    """
    Prepare dataset from raw videos and music files.
    Creates processed NPZ files organized by train/val/test splits.
    """
    
    raw_path = Path(raw_data_dir)
    output_path = Path(output_dir)
    
    if not raw_path.exists():
        logger.error(f"Raw data directory not found: {raw_path}")
        logger.info(f"Please run: python download_dataset.py")
        return False
    
    # Create output directories
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "train").mkdir(exist_ok=True)
    (output_path / "val").mkdir(exist_ok=True)
    (output_path / "test").mkdir(exist_ok=True)
    
    # Find paired files
    pairs = find_paired_files(raw_path)
    
    if not pairs:
        logger.error("No paired dance-music files found!")
        logger.info("Expected structure:")
        logger.info("  data/raw/")
        logger.info("    video1.mp4 + music1.mid/wav")
        logger.info("    video2.mp4 + music2.mid/wav")
        return False
    
    # Process each pair
    processed_data = []
    
    for video_path, music_path in tqdm(pairs, desc="Processing pairs"):
        # Extract features
        dance_features = extract_dance_features(video_path)
        music_tokens = extract_music_tokens(music_path)
        
        if dance_features is None or music_tokens is None:
            logger.warning(f"Skipping pair: {video_path.name}")
            continue
        
        # Store processed pair
        pair_data = {
            'dance_features': dance_features,
            'music_tokens': music_tokens,
            'video_path': str(video_path),
            'music_path': str(music_path)
        }
        processed_data.append(pair_data)
    
    if not processed_data:
        logger.error("No valid pairs processed!")
        return False
    
    logger.info(f"\nSuccessfully processed {len(processed_data)} pairs")
    
    # Create train/val/test split
    indices = np.arange(len(processed_data))
    np.random.shuffle(indices)
    
    train_count = int(len(indices) * train_ratio)
    val_count = int(len(indices) * val_ratio)
    
    train_indices = indices[:train_count]
    val_indices = indices[train_count:train_count + val_count]
    test_indices = indices[train_count + val_count:]
    
    logger.info(f"\nCreating splits:")
    logger.info(f"  Train: {len(train_indices)} samples")
    logger.info(f"  Val:   {len(val_indices)} samples")
    logger.info(f"  Test:  {len(test_indices)} samples")
    
    # Save processed data
    splits = {
        'train': train_indices,
        'val': val_indices,
        'test': test_indices
    }
    
    for split_name, split_indices in splits.items():
        split_dir = output_path / split_name
        file_list = []
        
        for idx, data_idx in enumerate(split_indices):
            data = processed_data[data_idx]
            file_name = f"{split_name}_{idx:04d}"
            
            # Save NPZ
            npz_path = split_dir / f"{file_name}.npz"
            np.savez(
                npz_path,
                dance_features=data['dance_features'],
                music_tokens=data['music_tokens']
            )
            
            file_list.append(file_name)
        
        # Save file list
        with open(output_path / f"{split_name}_files.txt", 'w') as f:
            f.write('\n'.join(file_list))
        
        logger.info(f"  ✓ Saved {len(file_list)} {split_name} samples")
    
    # Save metadata
    metadata = {
        'total_samples': len(processed_data),
        'train_samples': len(train_indices),
        'val_samples': len(val_indices),
        'test_samples': len(test_indices),
        'input_dir': str(raw_path.absolute()),
        'output_dir': str(output_path.absolute())
    }
    
    with open(output_path / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"\n✓ Dataset preparation complete!")
    logger.info(f"Output: {output_path.absolute()}")
    
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare dance-music dataset for training")
    parser.add_argument("--raw-dir", default="data/raw", help="Raw data directory")
    parser.add_argument("--output-dir", default="data/prepared", help="Output directory")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Training split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    
    args = parser.parse_args()
    
    success = prepare_dataset(
        raw_data_dir=args.raw_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=1.0 - args.train_ratio - args.val_ratio
    )
    
    sys.exit(0 if success else 1)
