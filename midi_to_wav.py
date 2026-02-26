"""Simple MIDI to Audio Converter - Quick and Easy"""

import argparse
import sys
from pathlib import Path
import logging
import numpy as np
import pretty_midi
from scipy.io import wavfile

logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)
logger = logging.getLogger(__name__)


def synthesize_midi_to_wav(midi_path: str, output_path: str, 
                          sample_rate: int = 44100,
                          velocity_scale: float = 1.0) -> bool:
    """
    Convert MIDI file to WAV using simple synthesis.
    
    Args:
        midi_path: Path to MIDI file
        output_path: Path to save WAV file
        sample_rate: Audio sample rate (44100, 48000)
        velocity_scale: Velocity multiplier (0.5-2.0)
    
    Returns:
        True if successful
    """
    try:
        logger.info(f"🎵 Converting MIDI to WAV...")
        logger.info(f"   Input:  {midi_path}")
        
        # Load MIDI
        midi_data = pretty_midi.PrettyMIDI(midi_path)
        logger.info(f"   Duration: {midi_data.get_end_time():.1f} seconds")
        
        # Get duration
        duration = midi_data.get_end_time()
        duration = max(duration, 1.0)  # Minimum 1 second
        
        # Create audio array
        audio = np.zeros(int(sample_rate * duration))
        
        # Synthesize notes from all instruments
        for instrument in midi_data.instruments:
            logger.info(f"   Processing: {instrument.name or 'Unnamed'}...")
            
            for note in instrument.notes:
                # Note frequency
                frequency = pretty_midi.note_number_to_hz(note.pitch)
                
                # Note timing
                start_sample = int(note.start * sample_rate)
                end_sample = int(note.end * sample_rate)
                
                if end_sample > len(audio):
                    end_sample = len(audio)
                
                if start_sample >= len(audio):
                    continue
                
                duration_samples = end_sample - start_sample
                
                # Create note waveform (sine wave)
                t = np.arange(duration_samples) / sample_rate
                waveform = np.sin(2 * np.pi * frequency * t)
                
                # Apply amplitude envelope (fade in/out to avoid clicks)
                envelope = np.ones_like(waveform)
                fade_samples = min(int(sample_rate * 0.01), duration_samples // 10)  # 10ms fade
                
                if fade_samples > 0:
                    envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
                    envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
                
                # Apply velocity
                velocity = (note.velocity / 127.0) * velocity_scale
                waveform = waveform * envelope * velocity * 0.3  # Scale to prevent clipping
                
                # Add to audio
                audio[start_sample:end_sample] += waveform
        
        # Normalize to prevent clipping
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val * 0.95
        
        # Convert to 16-bit PCM
        audio_int16 = np.int16(audio * 32767)
        
        # Save WAV file
        wavfile.write(output_path, sample_rate, audio_int16)
        
        file_size_mb = Path(output_path).stat().st_size / (1024 * 1024)
        logger.info(f"   Output: {output_path}")
        logger.info(f"   Size:   {file_size_mb:.2f} MB")
        logger.info(f"✅ Conversion complete!")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Conversion failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Convert MIDI to WAV audio file",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python midi_to_wav.py music.mid
  python midi_to_wav.py music.mid -o output.wav
  python midi_to_wav.py music.mid --sample-rate 48000
  python midi_to_wav.py music.mid --velocity 1.5
        """
    )
    
    parser.add_argument('midi_file', 
                       help='Path to MIDI file to convert')
    parser.add_argument('-o', '--output', 
                       help='Output WAV file path (default: input_name.wav)')
    parser.add_argument('--sample-rate', type=int, default=44100,
                       choices=[22050, 44100, 48000, 96000],
                       help='Audio sample rate in Hz (default: 44100)')
    parser.add_argument('--velocity', type=float, default=1.0,
                       help='Velocity multiplier 0.1-2.0 (default: 1.0)')
    
    args = parser.parse_args()
    
    # Validate input file
    midi_path = Path(args.midi_file)
    if not midi_path.exists():
        logger.error(f"❌ File not found: {args.midi_file}")
        return 1
    
    # Determine output path
    if args.output:
        output_path = args.output
    else:
        output_path = midi_path.stem + '.wav'
    
    # Check if output already exists
    if Path(output_path).exists():
        logger.warning(f"⚠️  File already exists: {output_path}")
        response = input("Overwrite? (y/n): ").strip().lower()
        if response != 'y':
            logger.info("Cancelled.")
            return 1
    
    # Convert
    logger.info(f"\n{'='*50}")
    success = synthesize_midi_to_wav(
        str(midi_path),
        output_path,
        sample_rate=args.sample_rate,
        velocity_scale=args.velocity
    )
    logger.info(f"{'='*50}\n")
    
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
