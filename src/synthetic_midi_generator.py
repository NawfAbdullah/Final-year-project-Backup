"""Generate synthetic MIDI files for testing with keypoints data"""

import pretty_midi
import numpy as np
from pathlib import Path
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SyntheticMIDIGenerator:
    """Generate synthetic MIDI files based on genre and duration"""
    
    # Genre characteristics (pitch ranges, tempo, etc.)
    GENRE_CONFIG = {
        'gBR': {  # Brazilian Samba
            'tempo': 120,
            'base_pitch': 48,  # C3
            'pitch_range': 24,
            'style': 'rhythmic'
        },
        'gHO': {  # Hip Hop
            'tempo': 90,
            'base_pitch': 36,  # C2
            'pitch_range': 24,
            'style': 'rhythmic'
        },
        'gJB': {  # Jive/Ballroom
            'tempo': 160,
            'base_pitch': 60,  # C4
            'pitch_range': 12,
            'style': 'melodic'
        },
        'gJS': {  # Japanese Street Dance
            'tempo': 95,
            'base_pitch': 48,  # C3
            'pitch_range': 24,
            'style': 'rhythmic'
        },
        'gKR': {  # Korean Pop
            'tempo': 128,
            'base_pitch': 48,  # C3
            'pitch_range': 24,
            'style': 'melodic'
        },
        'gLH': {  # ?
            'tempo': 110,
            'base_pitch': 48,
            'pitch_range': 24,
            'style': 'mixed'
        },
        'gLO': {  # ?
            'tempo': 105,
            'base_pitch': 48,
            'pitch_range': 24,
            'style': 'rhythmic'
        },
        'gMH': {  # ?
            'tempo': 120,
            'base_pitch': 48,
            'pitch_range': 24,
            'style': 'melodic'
        },
        'gPO': {  # Pop
            'tempo': 125,
            'base_pitch': 48,
            'pitch_range': 24,
            'style': 'melodic'
        },
        'gWA': {  # Waacking
            'tempo': 125,
            'base_pitch': 48,
            'pitch_range': 24,
            'style': 'rhythmic'
        }
    }
    
    @staticmethod
    def generate_for_genre(genre: str, duration: float = 70.0) -> pretty_midi.PrettyMIDI:
        """
        Generate synthetic MIDI for given genre and duration.
        
        Args:
            genre: Genre code (e.g., 'gBR', 'gHO')
            duration: Duration in seconds
            
        Returns:
            pretty_midi.PrettyMIDI object
        """
        # Get genre config or use default
        config = SyntheticMIDIGenerator.GENRE_CONFIG.get(genre, {
            'tempo': 120,
            'base_pitch': 48,
            'pitch_range': 24,
            'style': 'mixed'
        })
        
        midi = pretty_midi.PrettyMIDI(initial_tempo=config['tempo'])
        instrument = pretty_midi.Instrument(
            program=0,  # Acoustic Grand Piano
            is_drum=False
        )
        
        # Generate notes based on style
        current_time = 0.0
        note_duration = 0.5  # seconds per note
        
        # Create a sequence of notes
        np.random.seed(42)  # For reproducibility
        
        style = config['style']
        base_pitch = config['base_pitch']
        pitch_range = config['pitch_range']
        
        while current_time < duration:
            if style == 'rhythmic':
                # Rhythmic patterns (syncopated)
                if np.random.random() < 0.3:
                    note_duration = 0.25  # Sixteenth notes
                else:
                    note_duration = 0.5   # Eighth notes
                
                pitch = base_pitch + np.random.randint(0, pitch_range, 1)[0]
                velocity = np.random.randint(60, 100)
                
            elif style == 'melodic':
                # Melodic patterns (smooth progressions)
                note_duration = np.random.choice([0.5, 1.0], p=[0.6, 0.4])
                
                # Create smooth pitch movement
                if len(instrument.notes) > 0:
                    last_pitch = instrument.notes[-1].pitch
                    pitch_change = np.random.randint(-3, 4)
                    pitch = np.clip(last_pitch + pitch_change, base_pitch, base_pitch + pitch_range)
                else:
                    pitch = base_pitch + pitch_range // 2
                
                velocity = np.random.randint(70, 100)
                
            else:  # mixed
                note_duration = np.random.choice([0.25, 0.5, 1.0], p=[0.3, 0.5, 0.2])
                pitch = base_pitch + np.random.randint(0, pitch_range, 1)[0]
                velocity = np.random.randint(60, 100)
            
            # Create note
            note = pretty_midi.Note(
                velocity=int(velocity),
                pitch=int(pitch),
                start=current_time,
                end=current_time + note_duration
            )
            instrument.notes.append(note)
            current_time += note_duration
        
        midi.instruments.append(instrument)
        return midi
    
    @staticmethod
    def estimate_duration_from_frames(num_frames: int, fps: float = 30.0) -> float:
        """
        Estimate video duration from frame count.
        
        Args:
            num_frames: Number of frames in video
            fps: Frames per second
            
        Returns:
            Duration in seconds
        """
        return num_frames / fps


def generate_synthetic_midis(
    keypoints_dir: str,
    output_dir: str,
    force: bool = False
):
    """
    Generate synthetic MIDI files for all keypoint files.
    
    Args:
        keypoints_dir: Directory with .pkl files
        output_dir: Directory to save generated MIDI files
        force: Whether to overwrite existing MIDI files
    """
    import pickle
    
    keypoints_path = Path(keypoints_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    pkl_files = sorted(keypoints_path.glob("*.pkl"))
    logger.info(f"Found {len(pkl_files)} keypoint files")
    
    generated = 0
    skipped = 0
    
    for pkl_file in pkl_files:
        try:
            # Load keypoints to get genre and duration
            with open(pkl_file, 'rb') as f:
                data = pickle.load(f)
            
            genre = data.get('genre', 'gBR')
            keypoints = data.get('keypoints3d')
            num_frames = keypoints.shape[0] if keypoints is not None else 2091
            
            # Generate output filename
            music_id = data.get('music_id', pkl_file.stem)
            midi_file = output_path / f"{music_id}.mid"
            
            # Check if already exists
            if midi_file.exists() and not force:
                logger.info(f"Skipping {midi_file.name} (already exists)")
                skipped += 1
                continue
            
            # Estimate duration
            duration = SyntheticMIDIGenerator.estimate_duration_from_frames(num_frames)
            
            # Generate MIDI
            logger.info(f"Generating MIDI for {music_id} (genre: {genre}, duration: {duration:.1f}s)")
            midi = SyntheticMIDIGenerator.generate_for_genre(genre, duration)
            
            # Save MIDI
            midi.write(str(midi_file))
            logger.info(f"  ✓ Saved to {midi_file.name}")
            generated += 1
            
        except Exception as e:
            logger.error(f"Error processing {pkl_file.name}: {e}")
            continue
    
    logger.info(f"\n=== SUMMARY ===")
    logger.info(f"Generated: {generated} MIDI files")
    logger.info(f"Skipped: {skipped} files")
    logger.info(f"Total: {len(pkl_files)} files")
    logger.info(f"Output directory: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate synthetic MIDI files for testing")
    parser.add_argument(
        '--keypoints-dir',
        type=str,
        default='data/keypoints3d',
        help='Directory with pre-extracted 3D keypoints'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/raw/music',
        help='Output directory for synthetic MIDI files'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Overwrite existing MIDI files'
    )
    
    args = parser.parse_args()
    
    generate_synthetic_midis(
        args.keypoints_dir,
        args.output_dir,
        args.force
    )
