"""MIDI Playback and Audio Conversion Utilities"""

import pretty_midi
import numpy as np
from pathlib import Path
import logging
from typing import Optional
import subprocess
import sys

logger = logging.getLogger(__name__)


class MIDIAudioConverter:
    """Convert MIDI to audio (WAV/MP3) using various methods"""
    
    @staticmethod
    def midi_to_audio_with_fluidsynth(midi_path: str, output_path: str, soundfont: Optional[str] = None):
        """
        Convert MIDI to audio using FluidSynth (command line).
        
        Args:
            midi_path: Path to MIDI file
            output_path: Path to save audio (WAV/MP3)
            soundfont: Path to soundfont file (optional)
        """
        try:
            # Use default soundfont if available
            if soundfont is None:
                # Try to find default soundfonts on Windows
                common_paths = [
                    r"C:\Program Files\FluidSynth\share\soundfonts\default.sf2",
                    r"C:\Program Files (x86)\FluidSynth\share\soundfonts\default.sf2",
                ]
                for path in common_paths:
                    if Path(path).exists():
                        soundfont = path
                        break
            
            if soundfont is None:
                logger.warning("FluidSynth soundfont not found. Install FluidSynth for better audio quality.")
                return False
            
            # Command: fluidsynth -ni soundfont.sf2 input.mid -F output.wav
            cmd = ["fluidsynth", "-ni", soundfont, midi_path, "-F", output_path]
            subprocess.run(cmd, check=True, capture_output=True)
            
            logger.info(f"Successfully converted {midi_path} to {output_path} using FluidSynth")
            return True
            
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            logger.warning(f"FluidSynth conversion failed: {e}")
            return False
    
    @staticmethod
    def midi_to_audio_with_music21(midi_path: str, output_path: str, tempo_multiplier: float = 1.0):
        """
        Convert MIDI to audio using music21 (requires MuseScore or MuseScore alternative).
        
        Args:
            midi_path: Path to MIDI file
            output_path: Path to save audio (WAV)
            tempo_multiplier: Tempo adjustment (1.0 = normal speed)
        """
        try:
            from music21 import converter, instrument, environment
            
            # Load MIDI
            score = converter.parse(midi_path)
            
            # Set instrument if needed
            for part in score.parts:
                if part.getInstrument() is None:
                    part.insert(0, instrument.Piano())
            
            logger.info(f"Loaded MIDI: {midi_path}")
            logger.info(f"Duration: {score.highestTime:.1f} seconds")
            
            # Try to export using MuseScore
            try:
                # This requires MuseScore to be installed
                score.write('musicscore.wav', fp=output_path)
                logger.info(f"Converted to {output_path} using MuseScore")
                return True
            except Exception as e:
                logger.warning(f"MuseScore export failed: {e}. Trying alternative method...")
                return False
                
        except ImportError:
            logger.warning("music21 not available or MuseScore not installed")
            return False
        except Exception as e:
            logger.warning(f"music21 conversion failed: {e}")
            return False
    
    @staticmethod
    def midi_to_audio_synthetic(midi_path: str, output_path: str, 
                               sample_rate: int = 44100, duration_factor: float = 1.0,
                               min_duration: float = 5.0):
        """
        Synthetic MIDI playback using simple sine wave synthesis.
        Creates a basic WAV file from MIDI data.
        
        Args:
            midi_path: Path to MIDI file
            output_path: Path to save audio (WAV)
            sample_rate: Audio sample rate (Hz)
            duration_factor: Lengthens/shortens playback (>1 = slower)
            min_duration: Minimum duration if MIDI is too short (default: 5.0s)
        """
        try:
            import wave
            
            # Load MIDI
            midi = pretty_midi.PrettyMIDI(midi_path)
            
            # Get duration
            duration = midi.get_end_time() * duration_factor
            if duration <= 0:
                logger.error("MIDI file has no duration")
                return False
            
            # Ensure minimum duration for short MIDI files
            original_duration = duration
            if duration < min_duration:
                # Extend notes if MIDI is too short
                duration = min_duration
                # Stretch all notes proportionally
                if original_duration > 0:
                    stretch_factor = min_duration / original_duration
                    for instrument in midi.instruments:
                        for note in instrument.notes:
                            note.start *= stretch_factor
                            note.end *= stretch_factor
            
            num_samples = max(int(sample_rate * duration), sample_rate)
            
            # Initialize audio buffer
            audio = np.zeros(num_samples, dtype=np.float32)
            
            # Collect all notes
            total_notes = 0
            for instrument in midi.instruments:
                if instrument.is_drum:
                    continue  # Skip drums for simplicity
                total_notes += len(instrument.notes)
            
            if total_notes == 0:
                logger.warning("No non-drum notes found in MIDI")
            
            # Synthesize each note
            for instrument in midi.instruments:
                if instrument.is_drum:
                    continue  # Skip drums for simplicity
                
                for note in instrument.notes:
                    # Note times
                    start_sample = int(note.start * sample_rate * duration_factor)
                    end_sample = int(note.end * sample_rate * duration_factor)
                    
                    # Skip if note is outside valid range
                    if start_sample >= num_samples or end_sample < 0:
                        continue
                    
                    start_sample = max(0, start_sample)
                    end_sample = min(num_samples, end_sample)
                    
                    # Frequency from MIDI pitch
                    frequency = 440 * (2 ** ((note.pitch - 69) / 12))
                    
                    # Duration in samples
                    duration_samples = end_sample - start_sample
                    if duration_samples <= 0:
                        continue
                    
                    # Time array for this note
                    t = np.arange(duration_samples) / sample_rate
                    
                    # Amplitude from velocity (clamp to minimum)
                    amplitude = max(note.velocity, 20) / 127.0 * 0.2  # Normalize velocity
                    
                    # Add subtle pitch variation per note (tuning imperfection, makes it less synthetic)
                    # Very slight detuning from exact frequency
                    pitch_variation = np.random.uniform(-0.015, 0.015)  # ±1.5% frequency shift
                    frequency_varied = frequency * (1 + pitch_variation)
                    
                    # Envelope: attack, sustain, release
                    attack_samples = max(1, int(0.02 * sample_rate))    # 20ms attack
                    sustain_start = int(0.3 * duration_samples)  # Start release at 30% into note
                    release_samples = max(1, duration_samples - sustain_start)  # Rest is release
                    
                    envelope = np.ones(duration_samples, dtype=np.float32)
                    
                    # Attack: curved (power curve for more natural sound)
                    if attack_samples > 0 and attack_samples < duration_samples:
                        attack_curve = np.linspace(0, 1, attack_samples) ** 0.7  # Concave curve
                        envelope[:attack_samples] = attack_curve
                    
                    # Release: exponential decay (more natural than linear)
                    if release_samples > 1:
                        release_curve = np.exp(-3 * np.linspace(0, 1, release_samples)) * np.linspace(1, 0.1, release_samples)
                        envelope[sustain_start:sustain_start + release_samples] = release_curve
                    
                    # Generate richer waveform with harmonics
                    # Base sine wave using varied frequency
                    wave_data = amplitude * np.sin(2 * np.pi * frequency_varied * t)
                    
                    # Add harmonics for more natural sound (partial overtones)
                    # 2nd harmonic (octave) - adds brightness
                    wave_data += 0.3 * amplitude * np.sin(2 * np.pi * frequency_varied * 2 * t)
                    
                    # 3rd harmonic - adds complexity
                    wave_data += 0.15 * amplitude * np.sin(2 * np.pi * frequency_varied * 3 * t)
                    
                    # 4th harmonic - subtle presence
                    wave_data += 0.08 * amplitude * np.sin(2 * np.pi * frequency_varied * 4 * t)
                    
                    # Apply subtle triangle wave component for warmth
                    # Triangle wave approximation using sine harmonics
                    triangle = (8 / (np.pi ** 2)) * (
                        np.sin(2 * np.pi * frequency_varied * t) -
                        (1/9) * np.sin(2 * np.pi * frequency_varied * 3 * t) +
                        (1/25) * np.sin(2 * np.pi * frequency_varied * 5 * t)
                    )
                    wave_data = 0.8 * wave_data + 0.2 * triangle * amplitude
                    
                    # Add very slight frequency modulation for natural vibrato
                    vibrato_depth = 0.02  # 2% frequency variation
                    vibrato_rate = 5  # 5 Hz vibrato
                    vibrato = np.sin(2 * np.pi * vibrato_rate * t) * vibrato_depth
                    modulated_freq = frequency_varied * (1 + vibrato)
                    vibrato_wave = 0.05 * amplitude * np.sin(2 * np.pi * modulated_freq * t)
                    wave_data += vibrato_wave
                    
                    # Apply envelope
                    wave_data = wave_data * envelope
                    
                    # Add to audio buffer
                    audio[start_sample:end_sample] += wave_data[:duration_samples]
            
            # Normalize to prevent clipping
            max_val = np.max(np.abs(audio))
            if max_val > 0.01:  # Only normalize if there's significant content
                audio = audio / max_val * 0.95
            else:
                logger.warning("Audio buffer is mostly silent")
                
                # Add very subtle reverb/room presence for natural spaciousness
                # Simple reverb using delayed copies
                audio_with_reverb = audio.copy()
                delay_samples_1 = int(0.03 * sample_rate)  # 30ms delay
                delay_samples_2 = int(0.05 * sample_rate)  # 50ms delay
                
                if delay_samples_1 < len(audio):
                    delayed_1 = np.zeros_like(audio)
                    delayed_1[delay_samples_1:] = audio[:-delay_samples_1] * 0.3
                    audio_with_reverb += delayed_1
                
                if delay_samples_2 < len(audio):
                    delayed_2 = np.zeros_like(audio)
                    delayed_2[delay_samples_2:] = audio[:-delay_samples_2] * 0.15
                    audio_with_reverb += delayed_2
                
                # Normalize again after adding reverb
                max_val = np.max(np.abs(audio_with_reverb))
                if max_val > 0.01:
                    audio_with_reverb = audio_with_reverb / max_val * 0.95
                
                # Use reverb version
                audio = audio_with_reverb
                wav_file.setnchannels(1)  # Mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio_int16.tobytes())
            
            logger.info(f"Synthesized audio saved to {output_path}")
            logger.info(f"  Duration: {duration:.1f} seconds at {sample_rate} Hz")
            logger.info(f"  Notes synthesized: {total_notes}")
            return True
            
        except Exception as e:
            logger.error(f"Synthetic audio generation failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def play_midi(midi_path: str):
    """
    Play a MIDI file using available methods.
    
    Args:
        midi_path: Path to MIDI file
    """
    midi_path = str(midi_path)
    
    if not Path(midi_path).exists():
        logger.error(f"MIDI file not found: {midi_path}")
        return False
    
    logger.info(f"Playing: {midi_path}")
    
    # Try different playback methods
    methods = [
        ("Windows Media Player", lambda: _play_with_mplayer(midi_path)),
        ("VLC Media Player", lambda: _play_with_vlc(midi_path)),
        ("Default MIDI player", lambda: _play_with_default(midi_path)),
    ]
    
    for method_name, method_func in methods:
        try:
            logger.info(f"Trying {method_name}...")
            if method_func():
                logger.info(f"Playing with {method_name}")
                return True
        except Exception as e:
            logger.debug(f"{method_name} failed: {e}")
    
    logger.error("Could not play MIDI. Install VLC or use audio conversion instead:")
    logger.info("  python midi_player.py --convert your_file.mid --output audio.wav")
    return False


def _play_with_mplayer(midi_path: str) -> bool:
    """Play using Windows default MIDI player"""
    try:
        import subprocess
        subprocess.Popen(["start", midi_path], shell=True)
        return True
    except:
        return False


def _play_with_vlc(midi_path: str) -> bool:
    """Play using VLC media player"""
    try:
        import subprocess
        vlc_paths = [
            r"C:\Program Files\VideoLAN\VLC\vlc.exe",
            r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe",
        ]
        
        for vlc_path in vlc_paths:
            if Path(vlc_path).exists():
                subprocess.Popen([vlc_path, midi_path])
                return True
        return False
    except:
        return False


def _play_with_default(midi_path: str) -> bool:
    """Play using system default MIDI player"""
    try:
        import os
        os.startfile(midi_path)
        return True
    except:
        return False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="MIDI Playback and Audio Conversion")
    parser.add_argument('midi_file', nargs='?', help='MIDI file to play or convert')
    parser.add_argument('--play', action='store_true', help='Play the MIDI file')
    parser.add_argument('--convert', action='store_true', help='Convert MIDI to audio')
    parser.add_argument('--output', type=str, help='Output audio file path')
    parser.add_argument('--method', choices=['fluidsynth', 'music21', 'synthetic'], 
                       default='synthetic', help='Conversion method')
    parser.add_argument('--sample-rate', type=int, default=44100, help='Audio sample rate')
    
    args = parser.parse_args()
    
    if not args.midi_file:
        parser.print_help()
        return
    
    if args.play or (not args.convert and not args.output):
        # Play mode
        play_midi(args.midi_file)
    
    elif args.convert or args.output:
        # Conversion mode
        if not args.output:
            args.output = str(Path(args.midi_file).stem) + '.wav'
        
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        converter = MIDIAudioConverter()
        
        # Try conversion methods in order
        success = False
        
        if args.method == 'fluidsynth' or args.method == 'synthetic':
            success = converter.midi_to_audio_with_fluidsynth(args.midi_file, str(output_path))
        
        if not success and (args.method in ['music21', 'synthetic']):
            success = converter.midi_to_audio_with_music21(args.midi_file, str(output_path))
        
        if not success or args.method == 'synthetic':
            # Always try synthetic as fallback
            success = converter.midi_to_audio_synthetic(args.midi_file, str(output_path), args.sample_rate)
        
        if success:
            logger.info(f"✓ Audio saved to: {output_path}")
            logger.info(f"File size: {output_path.stat().st_size / (1024*1024):.1f} MB")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
