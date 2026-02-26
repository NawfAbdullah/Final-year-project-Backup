#!/usr/bin/env python
"""
Incremental training workflow for space-constrained environments.
Download → Prepare → Train → Delete raw files (keep prepared .npz data)
"""

import os
import shutil
import logging
import subprocess
import json
from pathlib import Path
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_disk_space(path='C:\\'):
    """Get available disk space in GB"""
    import shutil
    try:
        stat = shutil.disk_usage(path)
        total_gb = stat.total / (1024 ** 3)
        used_gb = stat.used / (1024 ** 3)
        available_gb = stat.free / (1024 ** 3)
        return available_gb, total_gb, used_gb
    except Exception as e:
        logger.warning(f"Could not check disk space: {e}")
        return 100, 500, 400  # Default estimate


def cleanup_raw_data(raw_dir='data/raw'):
    """Delete raw video files after preparation to save space"""
    if not os.path.exists(raw_dir):
        return 0
    
    total_freed = 0
    for ext in ['*.mp4', '*.avi', '*.mov', '*.wav', '*.flac']:
        for file in Path(raw_dir).glob(ext):
            try:
                size = file.stat().st_size / (1024 ** 2)  # Size in MB
                file.unlink()
                total_freed += size
                logger.info(f"  Deleted: {file.name} ({size:.1f} MB)")
            except Exception as e:
                logger.warning(f"  Failed to delete {file.name}: {e}")
    
    return total_freed


def run_command(cmd, description):
    """Run a shell command"""
    logger.info(f"\n{'='*60}")
    logger.info(f"{description}")
    logger.info(f"{'='*60}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        logger.error(f"Command failed: {cmd}")
        return False
    return True


def main():
    logger.info("Dance-to-Music Incremental Training Pipeline")
    logger.info("=" * 60)
    
    # Check disk space
    available, total, used = get_disk_space()
    logger.info(f"\nDisk Space: {used:.1f}/{total:.1f} GB used, {available:.1f} GB available")
    
    if available < 2:
        logger.warning("⚠️  Low disk space! Recommend at least 2 GB free.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Step 1: Ensure data directories exist
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/prepared', exist_ok=True)
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    # Workflow
    workflow = [
        ("Download Dataset", "python download_individual_files.py"),
        ("Extract Audio from Videos", "python extract_audio_from_videos.py"),
        ("Prepare Data", "python prepare_data.py"),
        ("Train Model", "python train.py --batch-size 4 --epochs 30 --learning-rate 0.0005"),
    ]
    
    stats = {
        'timestamp': datetime.now().isoformat(),
        'steps': []
    }
    
    for step_name, cmd in workflow:
        try:
            logger.info(f"\n[STEP] {step_name}")
            
            if not run_command(cmd, f"Running: {step_name}"):
                logger.error(f"Failed at step: {step_name}")
                stats['steps'].append({
                    'name': step_name,
                    'status': 'FAILED'
                })
                break
            
            stats['steps'].append({
                'name': step_name,
                'status': 'SUCCESS'
            })
            
            # After preparation, cleanup raw files to save space
            if step_name == "Prepare Data":
                logger.info("\n[CLEANUP] Removing raw video files to save space...")
                freed = cleanup_raw_data()
                logger.info(f"Freed {freed:.1f} MB of disk space")
                
                available, total, used = get_disk_space()
                logger.info(f"Disk Space now: {used:.1f}/{total:.1f} GB used, {available:.1f} GB available")
        
        except KeyboardInterrupt:
            logger.info("\n⚠️  Pipeline interrupted by user")
            break
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            stats['steps'].append({
                'name': step_name,
                'status': f'ERROR: {str(e)}'
            })
            break
    
    # Save statistics
    with open('logs/training_workflow.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    logger.info(f"\n{'='*60}")
    logger.info("Training workflow complete!")
    logger.info(f"{'='*60}")
    
    # Final disk space
    available, total, used = get_disk_space()
    logger.info(f"Final Disk Space: {used:.1f}/{total:.1f} GB used, {available:.1f} GB available")
    logger.info(f"Logs saved to: logs/training_workflow.json")


if __name__ == '__main__':
    main()
