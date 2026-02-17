"""Generate music from dance video"""

import argparse
import logging
from src.inference import DanceToMusicInference, MusicPostprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Generate music from dance video")
    parser.add_argument('video_path', type=str, help='Path to dance video')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to config file')
    parser.add_argument('--output', type=str, default='generated_music.mid',
                       help='Output MIDI file path')
    parser.add_argument('--temperature', type=float, default=1.2,
                       help='Sampling temperature (0.1-2.0, higher=more random)')
    parser.add_argument('--top-k', type=int, default=100,
                       help='Top-k filtering (50-150 for diversity, 10-30 for consistency)')
    parser.add_argument('--post-process', action='store_true', default=True,
                       help='Apply post-processing')
    parser.add_argument('--listen', action='store_true', default=False,
                       help='Play/convert generated MIDI to audio')
    parser.add_argument('--export-audio', type=str, metavar='PATH',
                       help='Export to audio file (WAV)')
    
    args = parser.parse_args()
    
    try:
        logger.info(f"Loading model from {args.model}")
        generator = DanceToMusicInference(args.model, args.config)
        
        logger.info(f"Generating music from {args.video_path}")
        midi = generator.generate_from_video(
            args.video_path,
            save_path=None,  # Don't save yet
            temperature=args.temperature,
            top_k=args.top_k
        )
        
        # Post-process if requested
        if args.post_process:
            logger.info("Applying post-processing")
            midi = MusicPostprocessor.apply_all(midi)
        
        # Save
        midi.write(args.output)
        logger.info(f"Saved MIDI to {args.output}")
        
        # Export to audio if requested
        if args.export_audio:
            logger.info(f"Converting to audio: {args.export_audio}")
            try:
                from midi_player import MIDIAudioConverter
                converter = MIDIAudioConverter()
                if converter.midi_to_audio_synthetic(args.output, args.export_audio):
                    logger.info(f"✓ Audio file saved: {args.export_audio}")
            except Exception as e:
                logger.warning(f"Audio export failed: {e}")
        
        # Play if requested
        if args.listen:
            logger.info("Opening MIDI for playback...")
            try:
                from midi_player import play_midi
                play_midi(args.output)
            except Exception as e:
                logger.warning(f"Playback failed: {e}")
                logger.info(f"MIDI file saved to: {args.output}")
        
    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == '__main__':
    main()
