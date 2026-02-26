#!/usr/bin/env python
"""
Process new keypoints and audio files into training dataset
"""

import os
import sys
import pickle
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm
import logging
from typing import Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))

from src.music_encoder import MusicTokenizer


def load_keypoints(keypoints_path: Path) -> Optional[np.ndarray]:
    """Load keypoints from pickle file"""
    try:
        with open(keypoints_path, 'rb') as f:
            data = pickle.load(f)
        
        # Handle different pickle formats
        if isinstance(data, dict):
            # If it's a dict, try to extract features
            if 'features' in data:
                features = data['features']
            elif 'pose' in data:
                features = data['pose']
            elif 'keypoints' in data:
                features = data['keypoints']
            else:
                # Try to use all values
                logger.warning(f"Unknown dict keys: {list(data.keys())}")
                return None
        elif isinstance(data, np.ndarray):
            features = data
        else:
            logger.warning(f"Unknown data type: {type(data)}")
            return None
        
        # Ensure correct shape (T, 199)
        if len(features.shape) == 1:
            logger.warning(f"Features have 1D shape, expected 2D")
            return None
        
        if features.shape[1] != 199:
            # Try to reshape if possible
            if features.size % 199 == 0:
                features = features.reshape(-1, 199)
            else:
                logger.warning(f"Feature dimension {features.shape[1]} != 199")
                return None
        
        return features.astype(np.float32)
    
    except Exception as e:
        logger.warning(f"Error loading {keypoints_path.name}: {e}")
        return None


def extract_music_tokens_from_audio(audio_path: Path) -> Optional[np.ndarray]:
    """Extract music tokens from audio file"""
    try:
        # Load audio
        audio, sr = librosa.load(str(audio_path), sr=None)
        
        logger.info(f"  Loaded audio: {len(audio)} samples at {sr} Hz")
        
        # Extract features using librosa
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        chroma = librosa.feature.chroma_cqt(y=audio, sr=sr)
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        
        # Get frame-level energy
        S = librosa.feature.melspectrogram(y=audio, sr=sr)
        energy = librosa.power_to_db(S).mean(axis=0)
        
        # Stack features and convert to tokens
        n_frames = mfcc.shape[1]
        tokens = []
        
        for i in range(n_frames):
            # Map chroma to pitch (0-127)
            pitch_class = np.argmax(chroma[:, i])
            velocity = int(np.clip(energy[i] * 2, 0, 127))
            
            # Create token: pitch first, then velocity
            pitch = int(pitch_class * 12 + 36)  # Start from C3
            pitch = np.clip(pitch, 0, 127)
            
            tokens.append(pitch)
            if velocity > 0:
                tokens.append(128 + velocity)  # Separate velocity tokens
        
        tokens = np.array(tokens, dtype=np.int32)
        logger.info(f"  Extracted {len(tokens)} music tokens")
        
        return tokens
    
    except Exception as e:
        logger.warning(f"Error loading {audio_path.name}: {e}")
        return None


def process_pair(
    keypoints_path: Path,
    audio_path: Path,
    output_dir: Path
) -> bool:
    """Process a keypoints-audio pair and save as NPZ"""
    
    base_name = keypoints_path.stem
    logger.info(f"Processing: {base_name}")
    
    # Load keypoints
    dance_features = load_keypoints(keypoints_path)
    if dance_features is None:
        return False
    
    logger.info(f"  Dance features shape: {dance_features.shape}")
    
    # Load audio and extract tokens
    music_tokens = extract_music_tokens_from_audio(audio_path)
    if music_tokens is None:
        return False
    
    # Pad or trim to match lengths if needed
    # For now, keep as is - the model should handle variable lengths
    
    # Save as NPZ
    output_path = output_dir / f"{base_name}.npz"
    try:
        np.savez(
            output_path,
            dance_features=dance_features,
            music_tokens=music_tokens
        )
        logger.info(f"  ✓ Saved to {output_path}")
        return True
    except Exception as e:
        logger.error(f"  ✗ Error saving NPZ: {e}")
        return False


def main():
    # Paths
    keypoints_dir = Path("data/raw/keypoints")
    audio_dir = Path("data/raw/audios")
    processed_dir = Path("data/processed")
    
    # Create output dirs
    for split in ["train", "val", "test"]:
        (processed_dir / split).mkdir(parents=True, exist_ok=True)
    
    # Find paired files
    keypoint_files = sorted(keypoints_dir.glob("*.pkl"))
    logger.info(f"Found {len(keypoint_files)} keypoint files")
    
    if not keypoint_files:
        logger.error("No keypoint files found!")
        return
    
    # Process each keypoint file
    processed_count = 0
    skipped_count = 0
    
    for i, keypoints_path in enumerate(tqdm(keypoint_files, desc="Processing")):
        base_name = keypoints_path.stem
        
        # Find matching audio file
        audio_path = audio_dir / f"{base_name}.wav"
        if not audio_path.exists():
            logger.warning(f"No matching audio for {base_name}")
            skipped_count += 1
            continue
        
        # Determine split (80% train, 10% val, 10% test)
        if i < len(keypoint_files) * 0.8:
            split = "train"
        elif i < len(keypoint_files) * 0.9:
            split = "val"
        else:
            split = "test"
        
        output_dir = processed_dir / split
        
        # Process pair
        if process_pair(keypoints_path, audio_path, output_dir):
            processed_count += 1
        else:
            skipped_count += 1
    
    logger.info(f"\n✓ Processing complete!")
    logger.info(f"  Processed: {processed_count}")
    logger.info(f"  Skipped: {skipped_count}")
    logger.info(f"  Total: {processed_count + skipped_count}")


if __name__ == "__main__":
    main()
