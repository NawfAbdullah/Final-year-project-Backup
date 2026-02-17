"""Validation script to test the project setup"""

import sys
import importlib

def check_import(module_name, display_name=None):
    """Check if a module can be imported"""
    if display_name is None:
        display_name = module_name
    
    try:
        mod = importlib.import_module(module_name)
        version = getattr(mod, '__version__', 'unknown')
        print(f"✓ {display_name:<20} OK (version: {version})")
        return True
    except ImportError as e:
        print(f"✗ {display_name:<20} FAILED - {e}")
        return False

def main():
    print("="*60)
    print("Dance-to-Music Generation Model - Setup Validation")
    print("="*60)
    
    # Check Python version
    print(f"\nPython Version: {sys.version}")
    if sys.version_info < (3, 8):
        print("⚠ Warning: Python 3.8+ recommended")
    
    # Check core packages
    print("\nChecking dependencies...")
    print("-"*60)
    
    required = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'torchaudio': 'TorchAudio',
        'cv2': 'OpenCV',
        'mediapipe': 'MediaPipe',
        'numpy': 'NumPy',
        'scipy': 'SciPy',
        'sklearn': 'Scikit-Learn',
        'librosa': 'Librosa',
        'pretty_midi': 'Pretty-MIDI',
        'matplotlib': 'Matplotlib',
        'pandas': 'Pandas',
        'yaml': 'PyYAML'
    }
    
    missing = []
    for module, display in required.items():
        if not check_import(module, display):
            missing.append(module)
    
    # Check CUDA availability
    print("\n" + "-"*60)
    print("GPU Support:")
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print(f"✓ CUDA Available: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Version: {torch.version.cuda}")
            print(f"  cuDNN Version: {torch.backends.cudnn.version()}")
        else:
            print("⚠ CUDA not available - will use CPU (slower)")
    except Exception as e:
        print(f"✗ Error checking CUDA: {e}")
    
    # Check local modules
    print("\n" + "-"*60)
    print("Local Modules:")
    local_modules = [
        ('src.dance_extractor', 'Dance Extractor'),
        ('src.music_generator', 'Music Generator'),
        ('src.music_encoder', 'Music Encoder'),
        ('src.trainer', 'Trainer'),
        ('src.inference', 'Inference'),
        ('src.utils', 'Utils'),
    ]
    
    local_missing = []
    for module, display in local_modules:
        if not check_import(module, display):
            local_missing.append(module)
    
    # Summary
    print("\n" + "="*60)
    print("Validation Summary:")
    print("="*60)
    
    if missing or local_missing:
        print(f"\n✗ Setup incomplete! Missing {len(missing) + len(local_missing)} components:")
        for m in missing:
            print(f"  - {m}")
        for m in local_missing:
            print(f"  - {m}")
        print("\nTo fix, run:")
        print("  pip install -r requirements.txt")
        return 1
    else:
        print("\n✓ All dependencies installed!")
        print("✓ Project structure is valid!")
        print("\nYou can now:")
        print("  1. Run: python notebooks/dance_to_music_example.ipynb")
        print("  2. Or: python train.py --config configs/default.yaml")
        print("  3. Or: python generate.py video.mp4 --output music.mid")
        return 0

if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
