"""Utility functions for data processing and visualization"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)


def visualize_dance_features(dance_features: np.ndarray, save_path: str = None):
    """
    Visualize dance feature time series.
    
    Args:
        dance_features: (T, feature_dim) array
        save_path: Path to save figure
    """
    T, feature_dim = dance_features.shape
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))
    
    # Position features
    axes[0].plot(dance_features[:, :99])
    axes[0].set_title('Position Features')
    axes[0].set_ylabel('Value')
    
    # Velocity features
    axes[1].plot(dance_features[:, 99:198])
    axes[1].set_title('Velocity Features')
    axes[1].set_ylabel('Value')
    
    # Energy features
    axes[2].plot(dance_features[:, 198:199])
    axes[2].set_title('Body Energy')
    axes[2].set_xlabel('Frame')
    axes[2].set_ylabel('Energy')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        logger.info(f"Saved visualization to {save_path}")
    
    plt.close()


def visualize_pose_sequence(frames: List[np.ndarray], save_path: str = None):
    """
    Create video visualization of pose sequence.
    
    Args:
        frames: List of frames with pose overlays
        save_path: Path to save video
    """
    if not frames:
        logger.warning("No frames to visualize")
        return
    
    height, width = frames[0].shape[:2]
    fps = 30
    
    if save_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
        
        for frame in frames:
            out.write(frame)
        
        out.release()
        logger.info(f"Saved pose video to {save_path}")


def compare_audio_features(original_audio: np.ndarray, generated_audio: np.ndarray, sr: int = 16000):
    """
    Compare spectral features of original and generated audio.
    
    Args:
        original_audio: Original audio waveform
        generated_audio: Generated audio waveform
        sr: Sample rate
    """
    import librosa
    
    # Compute spectrograms
    S_orig = librosa.feature.melspectrogram(y=original_audio, sr=sr)
    S_gen = librosa.feature.melspectrogram(y=generated_audio, sr=sr)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    librosa.display.specshow(librosa.power_to_db(S_orig, ref=np.max), sr=sr, ax=axes[0])
    axes[0].set_title('Original Audio Spectrogram')
    
    librosa.display.specshow(librosa.power_to_db(S_gen, ref=np.max), sr=sr, ax=axes[1])
    axes[1].set_title('Generated Audio Spectrogram')
    
    plt.tight_layout()
    plt.show()


def normalize_features(features: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float]]:
    """
    Normalize features to [-1, 1] range.
    
    Args:
        features: Input features
        
    Returns:
        Normalized features and (mean, std) for denormalization
    """
    mean = np.mean(features, axis=0, keepdims=True)
    std = np.std(features, axis=0, keepdims=True)
    std[std == 0] = 1.0  # Avoid division by zero
    
    normalized = (features - mean) / std
    normalized = np.clip(normalized, -3, 3) / 3  # Clip and scale
    
    return normalized, (mean, std)


def denormalize_features(normalized: np.ndarray, stats: Tuple[float, float]) -> np.ndarray:
    """
    Denormalize features.
    
    Args:
        normalized: Normalized features
        stats: (mean, std) tuple from normalize_features
        
    Returns:
        Denormalized features
    """
    mean, std = stats
    denormalized = normalized * 3 * std + mean
    return denormalized


def create_dance_music_datapoint(
    dance_features_path: str,
    music_path: str,
    output_path: str
):
    """
    Create a paired dance-music datapoint.
    
    Args:
        dance_features_path: Path to extracted dance features (.npy)
        music_path: Path to music file (.mid or .wav)
        output_path: Path to save combined datapoint (.npz)
    """
    from src.music_encoder import MusicTokenizer
    
    # Load dance features
    dance_features = np.load(dance_features_path)
    
    # Load and encode music
    tokenizer = MusicTokenizer()
    if music_path.endswith('.mid'):
        music_tokens = tokenizer.midi_to_tokens(music_path)
    else:
        raise NotImplementedError("Only MIDI supported currently")
    
    # Align lengths (simple synchronization)
    # In practice, this would use video timestamps
    music_tokens = music_tokens[:dance_features.shape[0] * 2]
    
    # Save combined datapoint
    np.savez(
        output_path,
        dance_features=dance_features,
        music_tokens=music_tokens
    )
    
    logger.info(f"Created datapoint: {output_path}")
    logger.info(f"  Dance shape: {dance_features.shape}")
    logger.info(f"  Music length: {len(music_tokens)}")


def analyze_dataset_statistics(data_dir: str):
    """
    Analyze statistics of the dataset.
    
    Args:
        data_dir: Directory containing .npz datapoints
    """
    from pathlib import Path
    
    data_path = Path(data_dir)
    dance_lengths = []
    music_lengths = []
    
    for npz_file in data_path.glob("**/*.npz"):
        try:
            data = np.load(npz_file)
            dance_lengths.append(data['dance_features'].shape[0])
            music_lengths.append(len(data['music_tokens']))
        except Exception as e:
            logger.warning(f"Error loading {npz_file}: {e}")
    
    if dance_lengths:
        print("\n=== Dataset Statistics ===")
        print(f"Number of samples: {len(dance_lengths)}")
        print(f"\nDance features:")
        print(f"  Min length: {min(dance_lengths)}")
        print(f"  Max length: {max(dance_lengths)}")
        print(f"  Mean length: {np.mean(dance_lengths):.1f}")
        print(f"\nMusic tokens:")
        print(f"  Min length: {min(music_lengths)}")
        print(f"  Max length: {max(music_lengths)}")
        print(f"  Mean length: {np.mean(music_lengths):.1f}")
