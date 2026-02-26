#!/usr/bin/env python
"""
Extract audio from video files to create paired dance-music datasets.
If videos contain music, this extracts it for training.
"""

import os
import logging
from pathlib import Path
import subprocess

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def extract_audio_ffmpeg(video_path, output_audio_path):
    """Extract audio from video using ffmpeg"""
    try:
        cmd = [
            'ffmpeg',
            '-i', video_path,
            '-q:a', '9',  # Quality (lower = better, 9 = fast)
            '-n',  # Don't overwrite
            output_audio_path,
            '-loglevel', 'error'
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False
    except Exception as e:
        logger.error(f"Error extracting audio: {e}")
        return False


def extract_audio_opencv(video_path, output_audio_path):
    """Extract audio using OpenCV (fallback if ffmpeg unavailable)"""
    try:
        import cv2
        import numpy as np
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return False
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.warning(f"OpenCV cannot extract audio. Use ffmpeg or extract separately.")
        cap.release()
        return False
    except Exception as e:
        logger.error(f"OpenCV error: {e}")
        return False


def extract_audio_librosa(video_path, output_audio_path):
    """Extract audio using librosa (alternative approach)"""
    try:
        import librosa
        import soundfile as sf
        
        # Librosa can load audio from videos
        # This is slower but doesn't require ffmpeg
        logger.info(f"  Using librosa to extract audio (slower)...")
        y, sr = librosa.load(video_path, sr=44100, mono=True)
        sf.write(output_audio_path, y, sr)
        return True
    except Exception as e:
        logger.error(f"Librosa error: {e}")
        return False


def extract_audios_from_videos(raw_dir='data/raw', output_dir='data/raw'):
    """Extract audio from all video files"""
    os.makedirs(output_dir, exist_ok=True)
    
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
    video_files = []
    
    # Find all video files
    for ext in video_extensions:
        video_files.extend(Path(raw_dir).glob(f'*{ext}'))
    
    if not video_files:
        logger.error(f"No video files found in {raw_dir}")
        return 0, 0
    
    logger.info(f"Found {len(video_files)} video files")
    logger.info("Attempting to extract audio from videos...")
    
    successful = 0
    failed = 0
    
    for idx, video_path in enumerate(video_files, 1):
        video_name = video_path.stem
        audio_path = Path(output_dir) / f"{video_name}.wav"
        
        # Skip if audio already exists
        if audio_path.exists():
            logger.info(f"[{idx}/{len(video_files)}] ✓ Audio already extracted: {audio_path.name}")
            successful += 1
            continue
        
        logger.info(f"[{idx}/{len(video_files)}] Extracting audio from {video_path.name}...")
        
        # Try ffmpeg first (fastest and most reliable)
        if extract_audio_ffmpeg(str(video_path), str(audio_path)):
            size_mb = audio_path.stat().st_size / (1024 ** 2)
            logger.info(f"  ✓ Success ({size_mb:.1f} MB)")
            successful += 1
        # Fallback to librosa if ffmpeg not available
        elif extract_audio_librosa(str(video_path), str(audio_path)):
            size_mb = audio_path.stat().st_size / (1024 ** 2)
            logger.info(f"  ✓ Success with librosa ({size_mb:.1f} MB)")
            successful += 1
        else:
            logger.error(f"  ✗ Failed to extract audio")
            failed += 1
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Audio Extraction Summary:")
    logger.info(f"  Total videos: {len(video_files)}")
    logger.info(f"  Successful: {successful}")
    logger.info(f"  Failed: {failed}")
    logger.info(f"  Audio files saved to: {output_dir}")
    logger.info(f"{'='*60}")
    
    return successful, failed


if __name__ == '__main__':
    logger.info("Audio Extraction from Videos")
    logger.info("=" * 60)
    logger.info("This extracts audio/music from video files for training")
    logger.info("")
    
    # Check if ffmpeg is available
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, timeout=2)
        logger.info("✓ ffmpeg found (will use this for fast extraction)")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        logger.warning("⚠️  ffmpeg not found. Will use librosa (slower).")
        logger.warning("  To speed up: pip install ffmpeg")
    
    logger.info("")
    
    successful, failed = extract_audios_from_videos()
    
    if failed == 0:
        logger.info("\n✓ All audio files extracted successfully!")
        logger.info("Next run: python prepare_data.py")
    else:
        logger.warning(f"\n⚠️  {failed} files failed to extract.")
        logger.warning("  Install ffmpeg: https://ffmpeg.org/download.html")
        logger.warning("  Or use: pip install librosa soundfile")
