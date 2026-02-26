"""Batch MIDI to WAV Converter"""

import argparse
import sys
from pathlib import Path
import logging
from midi_to_wav import synthesize_midi_to_wav

logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)
logger = logging.getLogger(__name__)


def batch_convert(pattern: str, output_dir: str = None, 
                 sample_rate: int = 44100,
                 velocity: float = 1.0) -> int:
    """
    Convert multiple MIDI files matching a pattern.
    
    Args:
        pattern: Glob pattern (e.g., "generated_*.mid")
        output_dir: Output directory (default: same as input)
        sample_rate: Audio sample rate
        velocity: Velocity multiplier
    
    Returns:
        Number of successfully converted files
    """
    # Find matching files
    midi_files = sorted(Path('.').glob(pattern))
    
    if not midi_files:
        logger.error(f"❌ No files matching: {pattern}")
        return 0
    
    logger.info(f"Found {len(midi_files)} files to convert\n")
    
    # Create output directory if needed
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    successful = 0
    for idx, midi_file in enumerate(midi_files, 1):
        logger.info(f"[{idx}/{len(midi_files)}] {midi_file.name}")
        
        # Determine output path
        if output_dir:
            output_file = Path(output_dir) / (midi_file.stem + '.wav')
        else:
            output_file = midi_file.stem + '.wav'
        
        # Convert
        if synthesize_midi_to_wav(str(midi_file), str(output_file), 
                                 sample_rate=sample_rate,
                                 velocity_scale=velocity):
            successful += 1
        
        logger.info("")  # Blank line
    
    return successful


def main():
    parser = argparse.ArgumentParser(
        description="Batch convert MIDI files to WAV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python batch_midi_to_wav.py "generated_*.mid"
  python batch_midi_to_wav.py "generated_*.mid" -o wav_files/
  python batch_midi_to_wav.py "generated_*.mid" --velocity 1.5
        """
    )
    
    parser.add_argument('pattern', 
                       help='Glob pattern for MIDI files (e.g., "*.mid")')
    parser.add_argument('-o', '--output', 
                       help='Output directory (default: current directory)')
    parser.add_argument('--sample-rate', type=int, default=44100,
                       choices=[22050, 44100, 48000, 96000],
                       help='Audio sample rate in Hz (default: 44100)')
    parser.add_argument('--velocity', type=float, default=1.0,
                       help='Velocity multiplier 0.1-2.0 (default: 1.0)')
    
    args = parser.parse_args()
    
    logger.info(f"\n{'='*50}")
    logger.info("🎵 Batch MIDI to WAV Converter")
    logger.info(f"{'='*50}\n")
    
    successful = batch_convert(
        args.pattern,
        output_dir=args.output,
        sample_rate=args.sample_rate,
        velocity=args.velocity
    )
    
    logger.info(f"{'='*50}")
    logger.info(f"✅ Converted {successful} files successfully")
    logger.info(f"{'='*50}\n")
    
    return 0 if successful > 0 else 1


if __name__ == '__main__':
    sys.exit(main())
