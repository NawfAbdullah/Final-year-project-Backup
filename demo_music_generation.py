"""Demo: Generate multiple music samples from dance videos"""

import torch
import numpy as np
from pathlib import Path
import yaml
import logging
import pretty_midi

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

from src.music_generator import DanceToMusicModel


def load_model(model_path: str, config_path: str, device: torch.device):
    """Load trained model"""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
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
    
    return model, config


def tokens_to_midi(tokens: np.ndarray, output_path: str, tempo: int = 120, beat_duration: float = 0.5):
    """Convert token sequence to MIDI file"""
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)  # Piano
    
    notes = []
    current_time = 0
    
    for token in tokens:
        if token > 0 and token < 128:
            note = pretty_midi.Note(
                velocity=100,
                pitch=int(token % 128),
                start=current_time,
                end=current_time + beat_duration
            )
            notes.append(note)
        
        current_time += beat_duration
    
    instrument.notes = notes
    midi.instruments.append(instrument)
    midi.write(output_path)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*60)
    print("🎵 Dance-to-Music Generation Demo")
    print("="*60)
    
    # Load model
    print("\n📁 Loading model...")
    model, config = load_model('checkpoints/best_model.pt', 'configs/default.yaml', device)
    print("✓ Model loaded")
    
    # Get sample files
    data_dir = Path('data/processed/train')
    files = sorted(list(data_dir.glob('*.npz')))[:5]  # First 5 samples
    
    if not files:
        logger.error("No training files found")
        return
    
    print(f"\n🎬 Generating music from {len(files)} dance samples...")
    print("-" * 60)
    
    for idx, file_path in enumerate(files, 1):
        print(f"\n[{idx}/{len(files)}] {file_path.stem}")
        
        # Load dance features
        data = np.load(file_path)
        dance_features = data['dance_features']
        
        # Trim/pad
        max_len = config['max_dance_length']
        if dance_features.shape[0] > max_len:
            dance_features = dance_features[:max_len]
        else:
            pad_len = max_len - dance_features.shape[0]
            dance_features = np.pad(dance_features, ((0, pad_len), (0, 0)), mode='constant')
        
        dance_tensor = torch.tensor(dance_features, dtype=torch.float32).unsqueeze(0).to(device)
        
        # Generate with different parameters
        styles = [
            {'temp': 0.8, 'top_k': 50, 'name': 'Classical'},
            {'temp': 1.0, 'top_k': 100, 'name': 'Balanced'},
            {'temp': 1.5, 'top_k': 150, 'name': 'Creative'},
        ]
        
        for style in styles:
            with torch.no_grad():
                tokens = model.generate(
                    dance_tensor,
                    max_length=config['max_music_length'],
                    temperature=style['temp'],
                    top_k=style['top_k']
                )
            
            tokens_np = tokens.cpu().numpy()[0]
            output_file = f"generated_{Path(file_path.stem).name}_{style['name'].lower()}.mid"
            tokens_to_midi(tokens_np, output_file)
            
            duration = len(tokens_np) * 0.5 / 60  # minutes
            print(f"  ✓ {style['name']:12} (temp={style['temp']}, top_k={style['top_k']:3}) → {output_file} ({duration:.1f}s)")
    
    print("\n" + "="*60)
    print("✅ Generation complete!")
    print("\nGenerated files:")
    for f in sorted(Path('.').glob('generated_*.mid')):
        size_kb = f.stat().st_size / 1024
        print(f"  • {f.name} ({size_kb:.1f} KB)")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
