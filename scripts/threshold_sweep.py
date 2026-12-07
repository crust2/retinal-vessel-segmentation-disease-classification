import argparse
import yaml
import torch
import numpy as np
import os
import json
import csv
import matplotlib.pyplot as plt
from PIL import Image
from src.preprocessing import preprocess_fundus_image
from src.graph_construction import generate_superpixels, extract_node_features, build_candidate_edges
from src.models.hybrid_model import HybridVesselSegmentationModel
from src.reconstruction import reconstruct_mask, binarize
from src.metrics import pixel_metrics
from src.dataset import RetinalDataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", help="Split to sweep over (must have ground truth)")
    parser.add_argument("--output-dir", dest="out_dir", required=True)
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    
    dataset = RetinalDataset(config=config, split=args.split)
    
    if len(dataset.mask_paths) == 0:
        print("The specified split does not have ground truth. Threshold sweep requires ground truth.")
        return
        
    node_feat_dim = dataset[0]["x"].shape[1]
    model = HybridVesselSegmentationModel(
        node_feat_dim=node_feat_dim,
        gnn_hidden=config["gnn"]["hidden_channels"],
        gnn_out=config["gnn"]["out_channels"],
        gnn_heads=config["gnn"]["heads"],
        gnn_layers=config["gnn"]["num_layers"],
        gnn_dropout=config["gnn"]["dropout"],
        d_model=config["transformer"]["d_model"],
        transformer_heads=config["transformer"]["nhead"],
        transformer_layers=config["transformer"]["num_layers"],
        transformer_ff_dim=config["transformer"]["dim_feedforward"],
        transformer_dropout=config["transformer"]["dropout"],
        classifier_hidden=config["classifier"]["hidden_dim"]
    ).to(device)
    
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    sweep_results = {t: [] for t in thresholds}
    
    print(f"Sweeping thresholds {thresholds} on {len(dataset)} images...")
    
    for i in range(len(dataset)):
        image_path = dataset.image_paths[i]
        mask_path = dataset.mask_paths[i]
        fov_path = dataset.fov_paths[i]
        
        img = np.array(Image.open(image_path))
        if img.ndim == 2: img = np.stack([img]*3, axis=-1)
        elif img.shape[2] > 3: img = img[:, :, :3]
            
        fov_mask = np.array(Image.open(fov_path))
        fov_mask = (fov_mask > 127).astype(bool)
        
        gt_mask = np.array(Image.open(mask_path))
        gt_mask = (gt_mask > 127).astype(bool)
            
        processed, fov_mask = preprocess_fundus_image(
            img, fov_mask, 
            clahe_clip_limit=config["preprocessing"]["clahe_clip_limit"],
            clahe_tile_grid_size=tuple(config["preprocessing"]["clahe_tile_grid_size"]),
            apply_denoise=config["preprocessing"]["apply_denoise"]
        )
        
        label_map, n_nodes = generate_superpixels(
            processed, fov_mask, 
            n_segments=config["graph"]["n_segments"],
            compactness=config["graph"]["compactness"]
        )
        
        x, pos = extract_node_features(
            processed, label_map, n_nodes, fov_mask,
            use_frangi=config["graph"]["use_frangi"],
            frangi_sigmas=tuple(config["graph"]["frangi_sigmas"])
        )
        
        edge_index = build_candidate_edges(label_map, n_nodes)
        
        with torch.no_grad():
            x_t = torch.from_numpy(x).float().to(device)
            edge_index_t = torch.from_numpy(edge_index).long().to(device)
            pos_t = torch.from_numpy(pos).float().to(device)
            node_probs = model.predict_proba(x_t, edge_index_t, pos_t).cpu().numpy()
            
        prob_mask = reconstruct_mask(node_probs, label_map)
        
        for t in thresholds:
            pred_mask = binarize(prob_mask, threshold=t)
            metrics = pixel_metrics(pred_mask, gt_mask, fov_mask, prob_mask)
            sweep_results[t].append(metrics)
            
    # Aggregate and save
    csv_path = os.path.join(args.out_dir, "threshold_sweep.csv")
    fieldnames = ["threshold", "dice", "sensitivity", "specificity", "accuracy", "precision", "auc"]
    
    means = {}
    best_dice = -1
    best_threshold = -1
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for t in thresholds:
            t_metrics = sweep_results[t]
            means[t] = {}
            for metric in fieldnames[1:]:
                means[t][metric] = np.mean([m[metric] for m in t_metrics if metric in m])
                
            row = {"threshold": t}
            row.update(means[t])
            writer.writerow(row)
            
            if means[t]["dice"] > best_dice:
                best_dice = means[t]["dice"]
                best_threshold = t
                
    print(f"Sweep complete. Best validation threshold based on Dice: {best_threshold} (Dice: {best_dice:.4f})")
    
    # Generate Plots
    t_vals = thresholds
    dice_vals = [means[t]["dice"] for t in t_vals]
    sens_vals = [means[t]["sensitivity"] for t in t_vals]
    spec_vals = [means[t]["specificity"] for t in t_vals]
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(t_vals, dice_vals, marker='o')
    plt.title('Threshold vs Dice')
    plt.xlabel('Threshold')
    plt.ylabel('Dice')
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.plot(t_vals, sens_vals, marker='o', color='orange')
    plt.title('Threshold vs Sensitivity')
    plt.xlabel('Threshold')
    plt.ylabel('Sensitivity')
    plt.grid(True)
    
    plt.subplot(1, 3, 3)
    plt.plot(t_vals, spec_vals, marker='o', color='green')
    plt.title('Threshold vs Specificity')
    plt.xlabel('Threshold')
    plt.ylabel('Specificity')
    plt.grid(True)
    
    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, "threshold_plots.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Plots saved to {plot_path}")

if __name__ == "__main__":
    main()
