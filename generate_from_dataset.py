"""Generate music from dance features in the dataset"""

import torch
import numpy as np
from pathlib import Path
import yaml
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

from src.music_generator import DanceToMusicModel
from src.music_encoder import MusicTokenizer
import pretty_midi


def generate_music_from_features(
    model_path: str,
    config_path: str,
    dance_features: np.ndarray,
    output_path: str = "generated_music.mid",
    temperature: float = 1.2,
    top_k: int = 100
):
    """Generate music from dance features"""
    
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    
    # Load model
    logger.info("Loading model...")
    model = DanceToMusicModel(
        dance_feature_dim=config['dance_feature_dim'],
        vocab_size=config['vocab_size'],
        condition_dim=config['condition_dim'],
        num_layers=config.get('num_layers', 2),
        num_heads=config.get('num_heads', 4),
        hidden_dim=config.get('hidden_dim', 256)
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    logger.info(f"✓ Model loaded from {model_path}")
    
    # Prepare dance features
    logger.info(f"Dance features shape: {dance_features.shape}")
    
    # Trim/pad to max_dance_length
    max_dance_len = config['max_dance_length']
    if dance_features.shape[0] > max_dance_len:
        dance_features = dance_features[:max_dance_len]
        logger.info(f"Trimmed to {max_dance_len} frames")
    else:
        pad_len = max_dance_len - dance_features.shape[0]
        dance_features = np.pad(dance_features, ((0, pad_len), (0, 0)), mode='constant')
        logger.info(f"Padded with {pad_len} frames")
    
    # Convert to tensor
    dance_tensor = torch.tensor(dance_features, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Generate music
    logger.info(f"Generating music (temperature={temperature}, top_k={top_k})...")
    with torch.no_grad():
        tokens = model.generate(
            dance_tensor,
            max_length=config['max_music_length'],
            temperature=temperature,
            top_k=top_k
        )
    
    tokens_np = tokens.cpu().numpy()[0]
    logger.info(f"Generated {len(tokens_np)} tokens")
    
    # Convert tokens to MIDI
    # Simple mapping: treat token as a note pitch (0-127)
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)  # Acoustic Grand Piano
    
    # Convert tokens to notes
    notes = []
    current_time = 0
    beat_duration = 0.5  # 500ms per token at 120 BPM
    
    for token in tokens_np:
        if token > 0 and token < 128:  # Valid MIDI note
            # Create note
            note = pretty_midi.Note(
                velocity=100,
                pitch=int(token % 128),
                start=current_time,
                end=current_time + beat_duration
            )
            notes.append(note)
        
        current_time += beat_duration
    
    # Add notes to instrument
    instrument.notes = notes
    midi.instruments.append(instrument)
    midi.write(output_path)
    
    logger.info(f"✓ Generated MIDI saved to {output_path}")
    return output_path


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate music from dance features")
    parser.add_argument('--data-file', type=str, help='Specific NPZ file from data/processed/train or val')
    parser.add_argument('--sample', type=int, default=0, help='Sample index to use')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pt',
                       help='Model checkpoint path')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Config file path')
    parser.add_argument('--output', type=str, default='generated_music.mid',
                       help='Output MIDI file path')
    parser.add_argument('--temperature', type=float, default=1.2,
                       help='Sampling temperature')
    parser.add_argument('--top-k', type=int, default=100,
                       help='Top-k filtering')
    parser.add_argument('--play', action='store_true', help='Play the generated MIDI')
    
    args = parser.parse_args()
    
    # Get dance features
    if args.data_file:
        # Load specific file
        file_path = Path(args.data_file)
        if not file_path.exists():
            # Try in data/processed
            file_path = Path('data/processed/train') / f"{args.data_file}.npz"
            if not file_path.exists():
                file_path = Path('data/processed/val') / f"{args.data_file}.npz"
        
        logger.info(f"Loading from {file_path}")
        data = np.load(file_path)
        dance_features = data['dance_features']
    else:
        # Use sample from training data
        data_dir = Path('data/processed/train')
        files = list(data_dir.glob('*.npz'))
        
        if not files:
            logger.error("No files found in data/processed/train")
            return
        
        sample_file = files[args.sample % len(files)]
        logger.info(f"Using sample file: {sample_file.name}")
        
        data = np.load(sample_file)
        dance_features = data['dance_features']
    
    # Generate music
    output = generate_music_from_features(
        model_path=args.model,
        config_path=args.config,
        dance_features=dance_features,
        output_path=args.output,
        temperature=args.temperature,
        top_k=args.top_k
    )
    
    logger.info(f"\n{'='*50}")
    logger.info(f"✓ Music generation complete!")
    logger.info(f"Output: {output}")
    logger.info(f"{'='*50}")
    
    # Play if requested
    if args.play:
        logger.info("Opening MIDI file for playback...")
        import subprocess
        import os
        
        if os.name == 'nt':  # Windows
            os.startfile(output)
        else:
            subprocess.run(['open', output])


if __name__ == '__main__':
    main()
