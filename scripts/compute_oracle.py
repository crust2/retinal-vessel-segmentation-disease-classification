import argparse
import yaml
import json
import pandas as pd
from tqdm import tqdm
import numpy as np
from src.dataset import RetinalDataset
from src.oracle import oracle_ceiling
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config yaml")
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    dataset = RetinalDataset(config, split="train")
    
    results = []
    
    print("Computing Oracle Ceiling on Training Set...")
    for i in tqdm(range(len(dataset))):
        data = dataset[i]
        metrics = oracle_ceiling(
            label_map=data["label_map"],
            pixel_gt_mask=data["gt_mask"],
            fov_mask=data["fov_mask"],
            n_nodes=data["n_nodes"],
            threshold=config["graph"]["vessel_fraction_threshold"]
        )
        metrics["image_path"] = data["image_path"]
        results.append(metrics)
        
    df = pd.DataFrame(results)
    os.makedirs("outputs/metrics", exist_ok=True)
    df.to_csv("outputs/metrics/oracle_metrics.csv", index=False)
    
    summary = {
        "mean_dice": float(df["dice"].mean()),
        "std_dice": float(df["dice"].std()),
        "mean_sensitivity": float(df["sensitivity"].mean()),
        "mean_specificity": float(df["specificity"].mean()),
        "mean_accuracy": float(df["accuracy"].mean()),
    }
    
    with open("outputs/metrics/oracle_summary.json", 'w') as f:
        json.dump(summary, f, indent=4)
        
    print("\nOracle Ceiling Results:")
    print(f"Mean Dice: {summary['mean_dice']:.4f} ± {summary['std_dice']:.4f}")
    print(f"Mean Sensitivity: {summary['mean_sensitivity']:.4f}")
    print(f"Mean Specificity: {summary['mean_specificity']:.4f}")
    
    if summary['mean_dice'] < 0.80:
        print("DIAGNOSIS: Oracle Dice < 0.80. The superpixel grid is likely a bottleneck. Consider increasing n_segments or decreasing compactness.")
    elif summary['mean_dice'] > 0.90:
        print("DIAGNOSIS: Oracle Dice > 0.90. The grid is adequate.")
        
    if summary['mean_sensitivity'] < summary['mean_specificity'] - 0.15:
        print("DIAGNOSIS: Sensitivity is much lower than specificity. Likely thin-vessel loss. Consider lowering vessel_fraction_threshold.")

if __name__ == "__main__":
    main()
