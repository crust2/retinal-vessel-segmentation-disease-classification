import os
import glob
from PIL import Image

def inspect_dataset():
    base_dir = "d:/aiml/retinal_vessel_segmentation/data/raw/DRIVE"
    print("--- DRIVE Dataset Inspection ---")
    
    dirs_to_check = []
    for root, dirs, files in os.walk(base_dir):
        if files:
            dirs_to_check.append(root)
            
    for d in sorted(dirs_to_check):
        files = os.listdir(d)
        print(f"\nDirectory: {os.path.relpath(d, base_dir)}")
        print(f"Number of files: {len(files)}")
        if len(files) > 0:
            # Check a couple of files for extensions and shapes
            sample_files = files[:2]
            print("Samples:")
            for f in sample_files:
                path = os.path.join(d, f)
                try:
                    with Image.open(path) as img:
                        print(f"  {f} - Shape: {img.size} (W, H), Mode: {img.mode}")
                except Exception as e:
                    print(f"  {f} - Error opening image: {e}")

if __name__ == "__main__":
    inspect_dataset()
