"""
Simple inference script to generate music from dance
"""

import sys
import torch
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from src.dance_extractor import DanceFeatureExtractor
from src.music_encoder import MusicTokenizer
from src.music_generator import DanceToMusicModel
from src.inference import DanceToMusicInference


def generate(video_path: str, checkpoint_path: str = "checkpoints/best_model.pt", output_path: str = "output_music.mid"):
    """
    Generate music from a dance video
    
    Args:
        video_path: Path to dance video (mp4, avi, etc.)
        checkpoint_path: Path to trained model checkpoint
        output_path: Output MIDI file path
    """
    
    print(f"🎬 Dance-to-Music Generation")
    print(f"Input video: {video_path}")
    print(f"Model: {checkpoint_path}\n")
    
    # Check files exist
    if not Path(video_path).exists():
        print(f"❌ Video not found: {video_path}")
        return False
    
    if not Path(checkpoint_path).exists():
        print(f"❌ Model not found: {checkpoint_path}")
        print(f"   Please train the model first: python train_simple.py")
        return False
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load config
    with open("configs/default.yaml") as f:
        config = yaml.safe_load(f)
    
    print("📊 Extracting dance features...")
    try:
        # Extract dance features
        extractor = DanceFeatureExtractor()
        pose_seq, frames = extractor.extract_pose_sequence(video_path)
        dance_features = extractor.compute_motion_features(pose_seq)
        print(f"   Extracted {len(dance_features)} frames")
    except Exception as e:
        print(f"❌ Error extracting features: {e}")
        return False
    
    print("🧠 Loading model...")
    try:
        # Create model
        model = DanceToMusicModel(
            dance_feature_dim=config['dance_feature_dim'],
            vocab_size=config['vocab_size'],
            condition_dim=config['condition_dim'],
            num_layers=config.get('num_layers', 4),
            num_heads=config.get('num_heads', 8),
            hidden_dim=config.get('hidden_dim', 512)
        ).to(device)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False
    
    print("🎵 Generating music...")
    try:
        # Convert dance features to tensor
        import torch
        dance_tensor = torch.tensor(dance_features, dtype=torch.float32).unsqueeze(0).to(device)
        
        # Generate music tokens
        with torch.no_grad():
            max_music_length = config['max_music_length']
            generated_tokens = []
            
            # Start with special token or first token
            current_token = torch.tensor([[0]], dtype=torch.long).to(device)
            
            for _ in range(max_music_length):
                # Generate next token
                output = model.generate_next(dance_tensor, torch.tensor([generated_tokens], dtype=torch.long).to(device) if generated_tokens else current_token)
                next_token = output.argmax(dim=-1)
                
                # Stop if pad token
                if next_token.item() == 256:
                    break
                    
                generated_tokens.append(next_token.item())
                current_token = next_token
        
        print(f"   Generated {len(generated_tokens)} music tokens")
    except Exception as e:
        print(f"❌ Error generating music: {e}")
        return False
    
    print("💾 Converting to MIDI...")
    try:
        # Convert tokens to MIDI
        tokenizer = MusicTokenizer()
        midi = tokenizer.tokens_to_midi(generated_tokens)
        midi.write(output_path)
        print(f"   ✅ Saved to: {output_path}\n")
    except Exception as e:
        print(f"❌ Error converting to MIDI: {e}")
        return False
    
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate music from dance video")
    parser.add_argument("video", help="Path to dance video")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt", help="Path to model checkpoint")
    parser.add_argument("--output", default="output_music.mid", help="Output MIDI file")
    
    args = parser.parse_args()
    
    success = generate(args.video, args.checkpoint, args.output)
    if not success:
        sys.exit(1)
