"""Setup script for organizing downloaded dataset into training structure"""

import argparse
import shutil
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_training_dirs(video_source: str, music_source: str):
    """
    Organize downloaded files into data directory structure
    
    Args:
        video_source: Path to folder with downloaded videos
        music_source: Path to folder with downloaded MIDI files
    """
    video_src = Path(video_source)
    music_src = Path(music_source)
    
    # Create data directories
    data_dir = Path('data')
    raw_dir = data_dir / 'raw'
    videos_dir = raw_dir / 'videos'
    music_dir = raw_dir / 'music'
    
    for dir_path in [videos_dir, music_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {dir_path}")
    
    # Copy videos
    if video_src.exists():
        video_files = list(video_src.glob('*.mp4')) + list(video_src.glob('*.avi')) + \
                     list(video_src.glob('*.mov')) + list(video_src.glob('*.mkv'))
        logger.info(f"Found {len(video_files)} video files")
        
        for video_file in video_files:
            dest = videos_dir / video_file.name
            if not dest.exists():
                shutil.copy2(video_file, dest)
                logger.info(f"Copied: {video_file.name}")
            else:
                logger.info(f"Already exists: {video_file.name}")
    else:
        logger.warning(f"Video source not found: {video_source}")
    
    # Copy MIDI files
    if music_src.exists():
        music_files = list(music_src.glob('*.mid')) + list(music_src.glob('*.midi'))
        logger.info(f"Found {len(music_files)} MIDI files")
        
        for midi_file in music_files:
            dest = music_dir / midi_file.name
            if not dest.exists():
                shutil.copy2(midi_file, dest)
                logger.info(f"Copied: {midi_file.name}")
            else:
                logger.info(f"Already exists: {midi_file.name}")
    else:
        logger.warning(f"Music source not found: {music_source}")
    
    # Summary
    video_count = len(list(videos_dir.glob('*')))
    midi_count = len(list(music_dir.glob('*')))
    
    logger.info("\n" + "="*50)
    logger.info("Setup Complete!")
    logger.info("="*50)
    logger.info(f"Videos: {video_count} files in {videos_dir}")
    logger.info(f"MIDI: {midi_count} files in {music_dir}")
    logger.info(f"\nNext step: Run data preparation")
    logger.info(f"python src/prepare_data.py --video-dir {videos_dir} --music-dir {music_dir}")
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Setup training dataset structure")
    parser.add_argument('--video', type=str, required=True,
                       help='Source directory with downloaded videos')
    parser.add_argument('--music', type=str, required=True,
                       help='Source directory with downloaded MIDI files')
    
    args = parser.parse_args()
    
    setup_training_dirs(args.video, args.music)
