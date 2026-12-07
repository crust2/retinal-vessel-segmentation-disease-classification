import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import yaml
import time
import os
import json
from src.dataset import RetinalDataset
from src.oracle import oracle_ceiling
from src.graph_construction import generate_superpixels
from tqdm import tqdm
from PIL import Image
from src.preprocessing import preprocess_fundus_image
import concurrent.futures
import functools

def process_image(img_data, n_seg, comp, threshold):
    processed, mask, fov_mask = img_data
    
    start_time = time.time()
    label_map, n_nodes = generate_superpixels(processed, fov_mask, n_segments=n_seg, compactness=comp)
    proc_time = time.time() - start_time
    
    metrics = oracle_ceiling(label_map, mask, fov_mask, n_nodes, threshold)
    metrics["proc_time"] = proc_time
    return metrics

def main():
    with open("configs/drive.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    dataset = RetinalDataset(config, split="train")
    
    n_segments_list = [1000, 2000, 4000, 8000]
    compactness_list = [0.01, 0.05, 0.1, 0.2]
    
    results = []
    
    print("Loading raw images...")
    images_data = []
    for i in range(len(dataset.image_paths)):
        img = np.array(Image.open(dataset.image_paths[i]))
        if img.ndim == 2: img = np.stack([img]*3, axis=-1)
        elif img.shape[2] > 3: img = img[:, :, :3]
            
        mask = np.array(Image.open(dataset.mask_paths[i]))
        mask = (mask > 127).astype(bool)
        
        fov_mask = np.array(Image.open(dataset.fov_paths[i]))
        fov_mask = (fov_mask > 127).astype(bool)
        
        processed, fov_mask = preprocess_fundus_image(
            img, fov_mask, 
            clahe_clip_limit=config["preprocessing"]["clahe_clip_limit"],
            clahe_tile_grid_size=tuple(config["preprocessing"]["clahe_tile_grid_size"]),
            apply_denoise=config["preprocessing"]["apply_denoise"]
        )
        images_data.append((processed, mask, fov_mask))
        
    threshold = config["graph"]["vessel_fraction_threshold"]
    
    for n_seg in n_segments_list:
        for comp in compactness_list:
            all_metrics = []
            func = functools.partial(process_image, n_seg=n_seg, comp=comp, threshold=threshold)
            with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
                all_metrics = list(tqdm(executor.map(func, images_data), total=len(images_data), desc=f"n={n_seg}, c={comp}", leave=False))
                
            mean_dice = np.mean([m["dice"] for m in all_metrics])
            std_dice = np.std([m["dice"] for m in all_metrics])
            mean_sens = np.mean([m["sensitivity"] for m in all_metrics])
            mean_spec = np.mean([m["specificity"] for m in all_metrics])
            mean_time = np.mean([m["proc_time"] for m in all_metrics])
            
            results.append({
                "n_segments": n_seg,
                "compactness": comp,
                "mean_dice": float(mean_dice),
                "std_dice": float(std_dice),
                "mean_sensitivity": float(mean_sens),
                "mean_specificity": float(mean_spec),
                "processing_time": float(mean_time)
            })
            print(f"n_segments={n_seg}, compactness={comp} => Mean Dice: {mean_dice:.4f}, Sens: {mean_sens:.4f}, Spec: {mean_spec:.4f}, Time/img: {mean_time:.3f}s")

    os.makedirs("outputs/oracle", exist_ok=True)

    df = pd.DataFrame(results)
    df.to_csv("outputs/oracle/slic_sweep.csv", index=False)
    
    with open("outputs/oracle/slic_sweep.json", "w") as f:
        json.dump(results, f, indent=4)
    
    pivot = df.pivot(index="compactness", columns="n_segments", values="mean_dice")
    fig, ax = plt.subplots(figsize=(10, 8))
    cax = ax.matshow(pivot.values, cmap="viridis")
    fig.colorbar(cax)
    
    # Set ticks
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    
    ax.set_xlabel("n_segments")
    ax.set_ylabel("compactness")
    
    # Annotate
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.values[i, j]:.4f}", ha="center", va="center", color="w")
            
    plt.title("Oracle Dice vs SLIC Parameters")
    plt.savefig("outputs/oracle/slic_sweep_plot.png")
    
    best_idx = df["mean_dice"].idxmax()
    best_config = df.loc[best_idx]
    print("\nBest Configuration:")
    print(best_config)

if __name__ == "__main__":
    main()
