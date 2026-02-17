"""Music encoding/decoding for symbolic music representation"""

import numpy as np
import pretty_midi
from typing import List, Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class MusicTokenizer:
    """Converts between MIDI events and token sequences"""
    
    def __init__(
        self,
        vocab_size: int = 256,
        num_pitches: int = 128,
        max_velocity: int = 127,
        time_resolution: int = 480  # ticks per quarter note
    ):
        """
        Args:
            vocab_size: Total vocabulary size
            num_pitches: Number of MIDI pitches (0-127)
            max_velocity: Maximum MIDI velocity
            time_resolution: Time resolution for quantization
        """
        self.vocab_size = vocab_size
        self.num_pitches = num_pitches
        self.max_velocity = max_velocity
        self.time_resolution = time_resolution
        
        # Token ranges - optimized for 256 vocab
        # Use only actually valid ranges
        self.pitch_token_start = 0
        self.pitch_token_end = min(128, vocab_size)
        
        self.velocity_token_start = 128
        self.velocity_token_end = min(256, vocab_size)
        
        # For remaining tokens, use as time/silence markers
        self.time_token_start = 240
        self.time_token_end = vocab_size - 2
        
        self.pad_token = vocab_size - 2
        self.eos_token = vocab_size - 1
    
    def midi_to_tokens(self, midi_path: str, duration: Optional[float] = None) -> np.ndarray:
        """
        Convert MIDI file to token sequence.
        
        Args:
            midi_path: Path to MIDI file
            duration: Maximum duration in seconds
            
        Returns:
            tokens: (seq_len,) array of token IDs
        """
        midi = pretty_midi.PrettyMIDI(midi_path)
        
        if duration:
            midi = self._trim_midi(midi, duration)
        
        events = self._midi_to_events(midi)
        tokens = self._events_to_tokens(events)
        
        logger.info(f"Converted MIDI to {len(tokens)} tokens")
        return tokens
    
    def tokens_to_midi(
        self,
        tokens: np.ndarray,
        tempo: int = 120,
        duration: float = None
    ) -> pretty_midi.PrettyMIDI:
        """
        Convert token sequence to MIDI.
        
        Args:
            tokens: Token sequence
            tempo: Tempo in BPM
            duration: Maximum duration
            
        Returns:
            MIDI object
        """
        events = self._tokens_to_events(tokens)
        midi = self._events_to_midi(events, tempo)
        
        if duration:
            midi = self._trim_midi(midi, duration)
        
        logger.info(f"Converted {len(tokens)} tokens to MIDI")
        return midi
    
    def _midi_to_events(self, midi: pretty_midi.PrettyMIDI) -> List[Dict]:
        """Extract note events from MIDI"""
        events = []
        current_time = 0
        
        for instrument in midi.instruments:
            if instrument.is_drum:
                continue
            
            for note in sorted(instrument.notes, key=lambda n: n.start):
                # Time delta
                time_delta = int((note.start - current_time) * self.time_resolution)
                if time_delta > 0:
                    events.append({'type': 'time', 'value': time_delta})
                    current_time += time_delta / self.time_resolution
                
                # Note on
                events.append({
                    'type': 'note_on',
                    'pitch': note.pitch,
                    'velocity': note.velocity
                })
                
                # Note off
                time_delta = int((note.end - note.start) * self.time_resolution)
                if time_delta > 0:
                    events.append({'type': 'time', 'value': time_delta})
                
                events.append({
                    'type': 'note_off',
                    'pitch': note.pitch
                })
        
        return events
    
    def _events_to_tokens(self, events: List[Dict]) -> np.ndarray:
        """Convert events to token sequence"""
        tokens = []
        
        for event in events:
            if event['type'] == 'note_on':
                # Pitch token
                pitch_token = self.pitch_token_start + event['pitch']
                tokens.append(pitch_token)
                
                # Velocity token
                velocity_token = self.velocity_token_start + event['velocity']
                tokens.append(velocity_token)
            
            elif event['type'] == 'note_off':
                # Simple note off representation
                pass  # Can be implicit or add special token
            
            elif event['type'] == 'time':
                # Time token (quantized)
                time_value = min(event['value'], self.time_token_end - self.time_token_start - 1)
                time_token = self.time_token_start + time_value
                tokens.append(time_token)
        
        tokens.append(self.eos_token)
        return np.array(tokens, dtype=np.int64)
    
    def _tokens_to_events(self, tokens: np.ndarray) -> List[Dict]:
        """Convert tokens back to events with improved robustness"""
        events = []
        i = 0
        active_notes = {}  # pitch -> start_time
        current_time = 0.0
        
        while i < len(tokens):
            token = int(tokens[i])
            
            if token == self.eos_token or token == self.pad_token:
                break
            
            # Check for time token (comes before notes)
            if self.time_token_start <= token < self.time_token_end:
                time_value = token - self.time_token_start
                # Map time tokens to actual durations (in units of time_resolution)
                time_delta = max(10, (time_value + 1) * 10)  # Avoid zero duration
                events.append({'type': 'time', 'value': time_delta})
                current_time += time_delta / float(self.time_resolution)
                i += 1
                continue
            
            # Check pitch token
            if self.pitch_token_start <= token < self.pitch_token_end:
                pitch = token - self.pitch_token_start
                velocity = 64  # Default velocity if none found
                
                # Look for velocity token in next few positions (with some tolerance)
                if i + 1 < len(tokens):
                    velocity_token = int(tokens[i + 1])
                    if self.velocity_token_start <= velocity_token < self.velocity_token_end:
                        velocity = velocity_token - self.velocity_token_start
                        velocity = max(1, min(velocity, 127))  # Clamp to valid range
                        i += 2  # Skip both pitch and velocity
                    else:
                        # No velocity token following, use default and just advance by 1
                        i += 1
                else:
                    i += 1
                
                # Add note-on event
                events.append({
                    'type': 'note_on',
                    'pitch': pitch,
                    'velocity': velocity
                })
                
                # Store note start time for later closing
                active_notes[pitch] = (current_time, velocity)
                
                # Add implicit note-off after a short duration
                time_delta = max(10, int(0.25 * self.time_resolution))  # 250ms default duration
                events.append({'type': 'time', 'value': time_delta})
                current_time += time_delta / float(self.time_resolution)
                
                # Close this note
                if pitch in active_notes:
                    events.append({
                        'type': 'note_off',
                        'pitch': pitch
                    })
                    del active_notes[pitch]
                continue
            
            # Velocity token without prior pitch - skip
            if self.velocity_token_start <= token < self.velocity_token_end:
                i += 1
                continue
            
            # Unknown token - skip
            i += 1
        
        # Close any remaining open notes
        for pitch in list(active_notes.keys()):
            events.append({
                'type': 'note_off',
                'pitch': pitch
            })
        
        return events
    
    def _events_to_midi(self, events: List[Dict], tempo: int) -> pretty_midi.PrettyMIDI:
        """Build MIDI from events"""
        midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        instrument = pretty_midi.Instrument(program=0)
        midi.instruments.append(instrument)
        
        current_time = 0.0
        note_on_map = {}  # pitch -> (start_time, velocity)
        
        for event in events:
            if event['type'] == 'time':
                # Scale time token to seconds (assuming time_resolution = 480 ticks/quarter)
                current_time += event['value'] / float(self.time_resolution)
            
            elif event['type'] == 'note_on':
                pitch = event['pitch']
                velocity = event['velocity']
                note_on_map[pitch] = (current_time, velocity)
            
            elif event['type'] == 'note_off':
                pitch = event['pitch']
                if pitch in note_on_map:
                    start_time, velocity = note_on_map[pitch]
                    # Ensure end time is after start time
                    end_time = max(start_time + 0.1, current_time)  # Min 100ms duration
                    note = pretty_midi.Note(
                        velocity=int(velocity),
                        pitch=int(pitch),
                        start=start_time,
                        end=end_time
                    )
                    instrument.notes.append(note)
                    del note_on_map[pitch]
        
        # Close any remaining open notes
        for pitch, (start_time, velocity) in note_on_map.items():
            end_time = max(start_time + 0.1, current_time + 0.5)
            note = pretty_midi.Note(
                velocity=int(velocity),
                pitch=int(pitch),
                start=start_time,
                end=end_time
            )
            instrument.notes.append(note)
        
        return midi
    
    def _trim_midi(self, midi: pretty_midi.PrettyMIDI, duration: float) -> pretty_midi.PrettyMIDI:
        """Trim MIDI to specified duration"""
        midi.instruments[0].notes = [
            n for n in midi.instruments[0].notes
            if n.end <= duration
        ]
        return midi


class MusicalAnalyzer:
    """Analyzes musical properties of generated sequences"""
    
    @staticmethod
    def analyze_midi(midi: pretty_midi.PrettyMIDI) -> Dict:
        """Extract musical features from MIDI"""
        features = {}
        
        # Tempo
        features['tempo'] = midi.get_end_time()
        
        # Note statistics
        all_notes = []
        for instrument in midi.instruments:
            all_notes.extend(instrument.notes)
        
        if all_notes:
            features['num_notes'] = len(all_notes)
            pitches = [n.pitch for n in all_notes]
            features['avg_pitch'] = np.mean(pitches)
            features['pitch_range'] = np.max(pitches) - np.min(pitches)
            
            velocities = [n.velocity for n in all_notes]
            features['avg_velocity'] = np.mean(velocities)
            
            durations = [n.end - n.start for n in all_notes]
            features['avg_duration'] = np.mean(durations)
        
        return features
