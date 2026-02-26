"""Download dance-music dataset from Google Drive"""

import os
import sys
from pathlib import Path

def download_from_gdrive():
    """Download dataset from Google Drive using gdown or direct methods"""
    try:
        import gdown
    except ImportError:
        print("Installing gdown...")
        os.system(f"{sys.executable} -m pip install gdown")
        import gdown
    
    # Create data directory
    data_dir = Path("data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Google Drive folder ID from the shared link
    folder_id = "10YaioP6UV5EKvDRIDzrnCBwriXiWp5pK"
    
    print(f"Downloading dataset from Google Drive folder {folder_id}...")
    print("This may take a few minutes depending on dataset size...")
    
    try:
        # Download entire folder
        gdown.download_folder(
            url=f"https://drive.google.com/drive/folders/{folder_id}",
            output=str(data_dir),
            quiet=False,
            use_cookies=False
        )
        print(f"✓ Dataset downloaded successfully to {data_dir}")
        
        # List downloaded files
        files = list(data_dir.rglob("*"))
        print(f"\nDownloaded {len(files)} items:")
        for f in sorted(files)[:20]:  # Show first 20
            print(f"  - {f.relative_to(data_dir)}")
        if len(files) > 20:
            print(f"  ... and {len(files) - 20} more items")
        
        return True
    except Exception as e:
        print(f"✗ Error downloading dataset: {e}")
        print("\nAlternatively, you can:")
        print(f"1. Download manually from: https://drive.google.com/drive/folders/{folder_id}")
        print(f"2. Extract to: {data_dir.absolute()}")
        return False


if __name__ == "__main__":
    success = download_from_gdrive()
    sys.exit(0 if success else 1)
