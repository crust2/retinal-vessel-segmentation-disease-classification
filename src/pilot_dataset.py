"""
Multi-dataset PyTorch Dataset for the retinal vessel segmentation pilot.
Loads pre-cached graph structures from data/cache/pilot/{split}/.
"""
import os
import glob
from pathlib import Path
from typing import Dict, List, Optional
import torch
from torch.utils.data import Dataset


class PilotDataset(Dataset):
    """
    Dataset loader for multi-dataset pilot graphs (DRIVE, CHASE, FIVES).
    Reads pre-cached PyG / Data dictionaries directly from disk.
    """
    def __init__(self, cache_dir: str = "data/cache/pilot", split: str = "train"):
        self.cache_dir = Path(cache_dir) / split
        if not self.cache_dir.exists():
            raise FileNotFoundError(f"Pilot cache directory does not exist: {self.cache_dir}")
            
        self.graph_paths = sorted(list(self.cache_dir.glob("*.pt")))
        self.split = split
        
    def __len__(self) -> int:
        return len(self.graph_paths)
        
    def __getitem__(self, idx: int) -> Dict:
        path = self.graph_paths[idx]
        data = torch.load(path, weights_only=False)
        return data

    def get_summary(self) -> Dict:
        """Return dataset counts by source."""
        counts = {}
        for p in self.graph_paths:
            ds = p.name.split("_")[0]
            counts[ds] = counts.get(ds, 0) + 1
        return {
            "split": self.split,
            "total_samples": len(self.graph_paths),
            "by_dataset": counts,
        }
