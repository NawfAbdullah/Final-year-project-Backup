"""Utility script to manage pre-extracted keypoints data"""

import pickle
import json
import csv
from pathlib import Path
import argparse
import logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_keypoints_metadata(keypoints_dir: str, output_file: str = "keypoints_metadata.csv"):
    """
    Extract metadata from all keypoint pickle files and save as CSV.
    
    This creates a mapping between keypoint files and their metadata,
    useful for finding corresponding MIDI files.
    
    Args:
        keypoints_dir: Directory with .pkl files
        output_file: Output CSV file with metadata
    """
    keypoints_path = Path(keypoints_dir)
    pkl_files = sorted(keypoints_path.glob("*.pkl"))
    
    logger.info(f"Found {len(pkl_files)} keypoint files")
    
    metadata_list = []
    genre_count = defaultdict(int)
    music_id_count = defaultdict(int)
    
    for pkl_file in pkl_files:
        try:
            with open(pkl_file, 'rb') as f:
                data = pickle.load(f)
            
            genre = data.get('genre', 'unknown')
            music_id = data.get('music_id', 'unknown')
            keypoints_shape = data.get('keypoints3d').shape if 'keypoints3d' in data else None
            url = data.get('url', '')
            
            metadata_list.append({
                'filename': pkl_file.name,
                'stem': pkl_file.stem,
                'genre': genre,
                'music_id': music_id,
                'num_frames': keypoints_shape[0] if keypoints_shape else 0,
                'url': url
            })
            
            genre_count[genre] += 1
            music_id_count[music_id] += 1
            
        except Exception as e:
            logger.warning(f"Error reading {pkl_file.name}: {e}")
            continue
    
    # Save to CSV
    if metadata_list:
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['filename', 'stem', 'genre', 'music_id', 'num_frames', 'url'])
            writer.writeheader()
            writer.writerows(metadata_list)
        
        logger.info(f"Saved metadata to {output_file}")
    
    # Print summary
    logger.info(f"\n=== SUMMARY ===")
    logger.info(f"Total files: {len(metadata_list)}")
    logger.info(f"\nGenres:")
    for genre in sorted(genre_count.keys()):
        logger.info(f"  {genre}: {genre_count[genre]} files")
    logger.info(f"\nUnique Music IDs: {len(music_id_count)}")
    
    return metadata_list


def create_midi_mapping_template(keypoints_dir: str, output_file: str = "midi_mapping.json"):
    """
    Create a template JSON file for mapping keypoint files to MIDI files.
    
    Users should fill in the MIDI file paths corresponding to each keypoint file.
    
    Args:
        keypoints_dir: Directory with .pkl files
        output_file: Output JSON template file
    """
    keypoints_path = Path(keypoints_dir)
    pkl_files = sorted(keypoints_path.glob("*.pkl"))
    
    mapping = {}
    for pkl_file in pkl_files:
        try:
            with open(pkl_file, 'rb') as f:
                data = pickle.load(f)
            
            music_id = data.get('music_id', pkl_file.stem)
            
            mapping[pkl_file.stem] = {
                "keypoint_file": pkl_file.name,
                "music_id": music_id,
                "midi_path": f"<path-to-midi-for-{music_id}.mid>",
                "notes": "Add the path to the corresponding MIDI file"
            }
        except Exception as e:
            logger.warning(f"Error reading {pkl_file.name}: {e}")
            continue
    
    with open(output_file, 'w') as f:
        json.dump(mapping, f, indent=2)
    
    logger.info(f"Created MIDI mapping template: {output_file}")
    logger.info(f"Please fill in the 'midi_path' values with the actual MIDI file paths")
    
    return mapping


def validate_keypoints_files(keypoints_dir: str, check_shape: bool = True) -> dict:
    """
    Validate that all keypoint files are readable and have correct structure.
    
    Args:
        keypoints_dir: Directory with .pkl files
        check_shape: Whether to validate keypoints shape
        
    Returns:
        Dictionary with validation results
    """
    keypoints_path = Path(keypoints_dir)
    pkl_files = sorted(keypoints_path.glob("*.pkl"))
    
    results = {
        'total': len(pkl_files),
        'valid': 0,
        'invalid': 0,
        'errors': [],
        'shape_info': []
    }
    
    for pkl_file in pkl_files:
        try:
            with open(pkl_file, 'rb') as f:
                data = pickle.load(f)
            
            # Check required keys
            required_keys = ['keypoints3d', 'genre', 'music_id']
            missing_keys = [k for k in required_keys if k not in data]
            
            if missing_keys:
                results['invalid'] += 1
                results['errors'].append({
                    'file': pkl_file.name,
                    'error': f"Missing keys: {missing_keys}"
                })
                continue
            
            # Check shape
            keypoints = data['keypoints3d']
            if check_shape and keypoints.shape != (2091, 33, 3):
                logger.warning(f"Unexpected shape in {pkl_file.name}: {keypoints.shape}")
            
            results['valid'] += 1
            results['shape_info'].append({
                'file': pkl_file.name,
                'shape': keypoints.shape,
                'genre': data['genre'],
                'music_id': data['music_id']
            })
            
        except Exception as e:
            results['invalid'] += 1
            results['errors'].append({
                'file': pkl_file.name,
                'error': str(e)
            })
    
    logger.info(f"\n=== VALIDATION RESULTS ===")
    logger.info(f"Total files: {results['total']}")
    logger.info(f"Valid: {results['valid']}")
    logger.info(f"Invalid: {results['invalid']}")
    
    if results['errors']:
        logger.warning(f"\nErrors:")
        for err in results['errors'][:5]:  # Show first 5 errors
            logger.warning(f"  {err['file']}: {err['error']}")
        if len(results['errors']) > 5:
            logger.warning(f"  ... and {len(results['errors']) - 5} more errors")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Manage pre-extracted keypoints data")
    parser.add_argument(
        '--keypoints-dir',
        type=str,
        default='data/keypoints3d',
        help='Directory with pre-extracted 3D keypoints'
    )
    parser.add_argument(
        '--action',
        type=str,
        choices=['metadata', 'mapping', 'validate', 'all'],
        default='all',
        help='Action to perform'
    )
    
    args = parser.parse_args()
    
    if args.action in ['metadata', 'all']:
        logger.info("\n=== Extracting Metadata ===")
        extract_keypoints_metadata(args.keypoints_dir)
    
    if args.action in ['mapping', 'all']:
        logger.info("\n=== Creating MIDI Mapping Template ===")
        create_midi_mapping_template(args.keypoints_dir)
    
    if args.action in ['validate', 'all']:
        logger.info("\n=== Validating Keypoints ===")
        validate_keypoints_files(args.keypoints_dir)
