"""Quick audio playback helper for generated MIDI files"""

import os
import sys
import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def listen_to_midi(midi_file: str, auto_convert: bool = True):
    """
    Play a MIDI file or convert to audio and play.
    
    Args:
        midi_file: Path to MIDI file
        auto_convert: Convert to WAV if MIDI player not available
    """
    midi_path = Path(midi_file)
    
    if not midi_path.exists():
        logger.error(f"File not found: {midi_file}")
        return False
    
    logger.info(f"Playing: {midi_file}")
    
    # Try direct MIDI playback
    from midi_player import play_midi
    if play_midi(str(midi_path)):
        logger.info("✓ MIDI file is now playing")
        return True
    
    # Fallback: Convert to audio
    if auto_convert:
        logger.info("Converting MIDI to audio...")
        
        audio_file = midi_path.stem + '.wav'
        
        from midi_player import MIDIAudioConverter
        converter = MIDIAudioConverter()
        
        if converter.midi_to_audio_synthetic(str(midi_path), audio_file):
            logger.info(f"✓ Audio saved to: {audio_file}")
            logger.info(f"✓ File size: {Path(audio_file).stat().st_size / (1024*1024):.1f} MB")
            
            # Try to play the audio
            logger.info("Attempting to play audio file...")
            try:
                import subprocess
                if sys.platform == 'win32':
                    os.startfile(audio_file)
                else:
                    subprocess.Popen(['xdg-open', audio_file])
                logger.info("✓ Audio file opened")
                return True
            except Exception as e:
                logger.warning(f"Could not play audio: {e}")
                logger.info(f"You can manually open: {audio_file}")
                return True
    
    logger.error("Could not play MIDI or convert to audio")
    return False


def main():
    parser = argparse.ArgumentParser(description="Listen to generated MIDI files")
    parser.add_argument('midi_file', nargs='?', help='MIDI file to listen to')
    parser.add_argument('--no-convert', action='store_true',
                       help='Do not convert to WAV if MIDI player unavailable')
    
    args = parser.parse_args()
    
    if not args.midi_file:
        # Try to find the latest output_music.mid
        if Path('output_music.mid').exists():
            args.midi_file = 'output_music.mid'
        else:
            parser.print_help()
            return 1
    
    success = listen_to_midi(args.midi_file, auto_convert=not args.no_convert)
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
