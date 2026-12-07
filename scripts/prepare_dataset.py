import argparse
import yaml
from tqdm import tqdm
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# pyrefly: ignore [missing-import]
from src.dataset import RetinalDataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config yaml")
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    for split in ["train", "val", "test"]:
        print(f"Preparing {split} split...")
        try:
            dataset = RetinalDataset(config, split=split)
            for i in tqdm(range(len(dataset))):
                _ = dataset[i]
        except Exception as e:
            print(f"Could not prepare {split} split: {e}")

if __name__ == "__main__":
    main()
