import os
import glob
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torch
from .preprocessing import preprocess_fundus_image
from .graph_construction import generate_superpixels, extract_node_features, build_candidate_edges
from .utils import derive_node_labels
import logging

class RetinalDataset(Dataset):
    def __init__(self, config: dict, split: str = "train", split_ratio: float = 0.8):
        """
        config: Loaded from yaml
        split: "train", "val", or "test"
        """
        self.config = config
        self.split = split
        self.name = config["dataset"]["name"]
        
        self.data_dir = config["dataset"]["data_dir"]
        self.image_dir = config["dataset"]["image_dir"]
        self.mask_dir = config["dataset"]["mask_dir"]
        self.fov_dir = config["dataset"]["fov_dir"]
        
        # Determine dataset split
        if self.name == "DRIVE":
            if split in ["train", "val"]:
                self.image_paths = sorted(glob.glob(os.path.join(self.data_dir, config['dataset']['image_dir'], f"*{config['dataset']['image_ext']}")))
                self.mask_paths = sorted(glob.glob(os.path.join(self.data_dir, config['dataset']['mask_dir'], f"*{config['dataset']['mask_ext']}")))
                self.fov_paths = sorted(glob.glob(os.path.join(self.data_dir, config['dataset']['fov_dir'], f"*{config['dataset']['fov_ext']}")))
            else:
                self.image_paths = sorted(glob.glob(os.path.join(self.data_dir, config['dataset']['test_image_dir'], f"*{config['dataset']['image_ext']}")))
                self.mask_paths = sorted(glob.glob(os.path.join(self.data_dir, config['dataset']['test_mask_dir'], f"*{config['dataset']['mask_ext']}")))
                self.fov_paths = sorted(glob.glob(os.path.join(self.data_dir, config['dataset']['test_fov_dir'], f"*{config['dataset']['fov_ext']}")))
            
            if split == "train":
                self.image_paths = self.image_paths[:int(len(self.image_paths)*0.8)]
                self.mask_paths = self.mask_paths[:int(len(self.mask_paths)*0.8)]
                self.fov_paths = self.fov_paths[:int(len(self.fov_paths)*0.8)]
            elif split == "val":
                self.image_paths = self.image_paths[int(len(self.image_paths)*0.8):]
                self.mask_paths = self.mask_paths[int(len(self.mask_paths)*0.8):]
                self.fov_paths = self.fov_paths[int(len(self.fov_paths)*0.8):]
                
        else:
            # Random split strategy based on split_ratio
            base_dir = self.data_dir
            self.image_paths = sorted(glob.glob(os.path.join(base_dir, self.image_dir, f"*{config['dataset']['image_ext']}")))
            self.mask_paths = sorted(glob.glob(os.path.join(base_dir, self.mask_dir, f"*{config['dataset']['mask_ext']}")))
            if self.fov_dir:
                self.fov_paths = sorted(glob.glob(os.path.join(base_dir, self.fov_dir, f"*{config['dataset']['fov_ext']}")))
            else:
                self.fov_paths = [None] * len(self.image_paths)
                
            n_total = len(self.image_paths)
            n_train = int(n_total * split_ratio * 0.8)
            n_val = int(n_total * split_ratio * 0.2)
            
            # Simple static split by sorting
            if split == "train":
                self.image_paths = self.image_paths[:n_train]
                self.mask_paths = self.mask_paths[:n_train]
                self.fov_paths = self.fov_paths[:n_train]
            elif split == "val":
                self.image_paths = self.image_paths[n_train:n_train+n_val]
                self.mask_paths = self.mask_paths[n_train:n_train+n_val]
                self.fov_paths = self.fov_paths[n_train:n_train+n_val]
            else: # test
                self.image_paths = self.image_paths[n_train+n_val:]
                self.mask_paths = self.mask_paths[n_train+n_val:]
                self.fov_paths = self.fov_paths[n_train+n_val:]

        self.cache_dir = os.path.join("data", "cache", self.name, split)
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def __len__(self):
        return len(self.image_paths)
        
    def _get_cache_path(self, idx):
        basename = os.path.basename(self.image_paths[idx]).split('.')[0]
        return os.path.join(self.cache_dir, f"{basename}.pt")

    def __getitem__(self, idx):
        cache_path = self._get_cache_path(idx)
        if os.path.exists(cache_path):
            return torch.load(cache_path, weights_only=False)
            
        return self._process_and_cache(idx)
        
    def _process_and_cache(self, idx):
        # 1. Load images
        img = np.array(Image.open(self.image_paths[idx]))
        if img.ndim == 2:
            img = np.stack([img]*3, axis=-1)
        elif img.shape[2] > 3:
            img = img[:, :, :3]
            
        if idx < len(self.mask_paths):
            mask = np.array(Image.open(self.mask_paths[idx]))
            mask = (mask > 127).astype(bool)
            has_gt = True
        else:
            mask = np.zeros(img.shape[:2], dtype=bool)
            has_gt = False
        
        fov_mask = None
        if self.fov_paths[idx] is not None:
            fov_mask = np.array(Image.open(self.fov_paths[idx]))
            fov_mask = (fov_mask > 127).astype(bool)
            
        # 2. Preprocess
        processed, fov_mask = preprocess_fundus_image(
            img, fov_mask, 
            clahe_clip_limit=self.config["preprocessing"]["clahe_clip_limit"],
            clahe_tile_grid_size=tuple(self.config["preprocessing"]["clahe_tile_grid_size"]),
            apply_denoise=self.config["preprocessing"]["apply_denoise"]
        )
        
        # 3. Superpixels
        label_map, n_nodes = generate_superpixels(
            processed, fov_mask, 
            n_segments=self.config["graph"]["n_segments"],
            compactness=self.config["graph"]["compactness"]
        )
        
        # 4. Features
        x, pos = extract_node_features(
            processed, label_map, n_nodes, fov_mask,
            use_frangi=self.config["graph"]["use_frangi"],
            frangi_sigmas=tuple(self.config["graph"]["frangi_sigmas"])
        )
        
        # 5. Edges
        edge_index = build_candidate_edges(label_map, n_nodes)
        
        # 6. Labels
        y_node = derive_node_labels(label_map, mask, n_nodes, self.config["graph"]["vessel_fraction_threshold"])
        
        # Data dict
        data = {
            "x": torch.from_numpy(x).float(),
            "edge_index": torch.from_numpy(edge_index).long(),
            "pos": torch.from_numpy(pos).float(),
            "y_node": torch.from_numpy(y_node).float(),
            "label_map": label_map,
            "fov_mask": fov_mask,
            "gt_mask": mask,
            "has_gt": has_gt,
            "n_nodes": n_nodes,
            "image_path": self.image_paths[idx],
            "original_image": img,
        }
        
        torch.save(data, self._get_cache_path(idx))
        return data
