"""Inference pipeline for dance-to-music generation"""

import torch
import numpy as np
from pathlib import Path
import logging
from typing import Optional, Union
import yaml

logger = logging.getLogger(__name__)


class DanceToMusicInference:
    """Generate music from dance video"""
    
    def __init__(
        self,
        model_path: str,
        config_path: str,
        device: Optional[str] = None
    ):
        """
        Args:
            model_path: Path to trained model checkpoint
            config_path: Path to config file
            device: Device to use ('cuda' or 'cpu')
        """
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        logger.info(f"Using device: {self.device}")
        
        # Load config
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        # Load model with proper parameters from config
        from src.music_generator import DanceToMusicModel
        self.model = DanceToMusicModel(
            dance_feature_dim=self.config['dance_feature_dim'],
            vocab_size=self.config['vocab_size'],
            condition_dim=self.config['condition_dim'],
            embedding_dim=self.config.get('embedding_dim', 256),
            hidden_dim=self.config.get('hidden_dim', 512),
            num_layers=self.config.get('num_layers', 2),
            num_heads=self.config.get('num_heads', 8),
            max_seq_len=self.config.get('max_seq_len', 1024)
        ).to(self.device)
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        logger.info(f"Loaded model from {model_path}")
        
        # Load tokenizer
        from src.music_encoder import MusicTokenizer
        self.tokenizer = MusicTokenizer(
            vocab_size=self.config['vocab_size']
        )
    
    def generate_from_dance_features(
        self,
        dance_features: np.ndarray,
        max_length: Optional[int] = None,
        temperature: float = 1.0,
        top_k: int = 40,
        save_path: Optional[str] = None
    ):
        """
        Generate music from dance features.
        
        Args:
            dance_features: (T, feature_dim) array of dance features
            max_length: Maximum generation length (default: 2 * len(dance_features))
            temperature: Sampling temperature
            top_k: Top-k filtering
            save_path: Path to save generated MIDI
            
        Returns:
            MIDI object
        """
        if max_length is None:
            max_length = min(dance_features.shape[0] * 2, 1024)
        
        # Prepare input
        dance_tensor = torch.tensor(dance_features, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Generate music tokens
            tokens = self.model.generate(
                dance_tensor,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k
            )
        
        # Convert tokens to MIDI
        tokens_np = tokens.cpu().numpy()[0]
        midi = self.tokenizer.tokens_to_midi(
            tokens_np,
            tempo=self.config.get('default_tempo', 120),
            duration=None
        )
        
        if save_path:
            midi.write(save_path)
            logger.info(f"Saved MIDI to {save_path}")
        
        return midi
    
    def generate_from_video(
        self,
        video_path: str,
        save_path: Optional[str] = None,
        temperature: float = 1.0,
        top_k: int = 40
    ):
        """
        Generate music directly from video file.
        
        Args:
            video_path: Path to dance video
            save_path: Path to save generated MIDI
            temperature: Sampling temperature
            top_k: Top-k filtering
            
        Returns:
            MIDI object
        """
        from src.dance_extractor import DanceFeatureExtractor
        
        # Extract features
        extractor = DanceFeatureExtractor(fps=self.config.get('fps', 30))
        pose_sequence, _ = extractor.extract_pose_sequence(video_path)
        dance_features = extractor.compute_motion_features(pose_sequence)
        
        logger.info(f"Extracted dance features shape: {dance_features.shape}")
        
        # Generate music
        return self.generate_from_dance_features(
            dance_features,
            temperature=temperature,
            top_k=top_k,
            save_path=save_path
        )


class MusicPostprocessor:
    """Post-process generated MIDI for better quality"""
    
    @staticmethod
    def smooth_velocity(midi, window_size: int = 3):
        """Smooth velocity changes"""
        from scipy.ndimage import uniform_filter1d
        
        for instrument in midi.instruments:
            if not instrument.is_drum and instrument.notes:
                velocities = np.array([n.velocity for n in instrument.notes])
                smoothed = uniform_filter1d(velocities, size=window_size, mode='nearest')
                
                for note, vel in zip(instrument.notes, smoothed):
                    note.velocity = int(np.clip(vel, 0, 127))
        
        return midi
    
    @staticmethod
    def remove_short_notes(midi, min_duration: float = 0.05):
        """Remove notes shorter than threshold"""
        for instrument in midi.instruments:
            instrument.notes = [
                n for n in instrument.notes
                if (n.end - n.start) >= min_duration
            ]
        return midi
    
    @staticmethod
    def quantize_timing(midi, resolution: int = 480):
        """Quantize note timing to grid"""
        for instrument in midi.instruments:
            for note in instrument.notes:
                note.start = round(note.start * resolution) / resolution
                note.end = round(note.end * resolution) / resolution
        return midi
    
    @staticmethod
    def apply_all(midi):
        """Apply all post-processing"""
        midi = MusicPostprocessor.quantize_timing(midi)
        midi = MusicPostprocessor.remove_short_notes(midi)
        midi = MusicPostprocessor.smooth_velocity(midi)
        return midi


def inference_cli():
    """Command-line interface for inference"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Dance-to-Music Generation")
    parser.add_argument('video_path', type=str, help='Path to dance video')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pt', help='Model checkpoint')
    parser.add_argument('--config', type=str, default='configs/default.yaml', help='Config file')
    parser.add_argument('--output', type=str, default='output.mid', help='Output MIDI path')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('--top-k', type=int, default=40, help='Top-k filtering')
    
    args = parser.parse_args()
    
    # Generate music
    generator = DanceToMusicInference(args.model, args.config)
    midi = generator.generate_from_video(
        args.video_path,
        save_path=args.output,
        temperature=args.temperature,
        top_k=args.top_k
    )
    
    # Post-process
    midi = MusicPostprocessor.apply_all(midi)
    midi.write(args.output)
    
    logger.info(f"Generated music saved to {args.output}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    inference_cli()
