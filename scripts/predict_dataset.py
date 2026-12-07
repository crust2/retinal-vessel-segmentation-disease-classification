import argparse
import yaml
import torch
import numpy as np
import os
import json
import time
import glob
from PIL import Image
from src.preprocessing import preprocess_fundus_image
from src.graph_construction import generate_superpixels, extract_node_features, build_candidate_edges
from src.models.hybrid_model import HybridVesselSegmentationModel
from src.reconstruction import reconstruct_mask, binarize
from src.visualization import visualize_results
from src.metrics import pixel_metrics
from src.dataset import RetinalDataset
import csv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--output-dir", dest="out_dir", required=True)
    parser.add_argument("--threshold", type=float, default=None, help="Prediction threshold")
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    threshold = args.threshold if args.threshold is not None else config["inference"]["binarize_threshold"]
    device = torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    
    # Init dataset to get the files
    dataset = RetinalDataset(
        config=config,
        split=args.split
    )
    
    # Load model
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
    
    all_metrics = []
    
    for i in range(len(dataset)):
        # Load raw paths directly to preserve image names and original data for preprocessing
        image_path = dataset.image_paths[i]
        has_gt = len(dataset.mask_paths) > i
        mask_path = dataset.mask_paths[i] if has_gt else None
        fov_path = dataset.fov_paths[i]
        
        basename = os.path.basename(image_path).split('.')[0]
        print(f"Processing {basename}...")
        
        start_time = time.time()
        
        img = np.array(Image.open(image_path))
        if img.ndim == 2: img = np.stack([img]*3, axis=-1)
        elif img.shape[2] > 3: img = img[:, :, :3]
            
        fov_mask = np.array(Image.open(fov_path))
        fov_mask = (fov_mask > 127).astype(bool)
        
        gt_mask = None
        if has_gt and mask_path:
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
        pred_mask = binarize(prob_mask, threshold=threshold)
        
        inference_time = time.time() - start_time
        
        # Save Outputs
        bin_out_path = os.path.join(args.out_dir, f"{basename}_pred.png")
        Image.fromarray((pred_mask * 255).astype(np.uint8)).save(bin_out_path)
        
        prob_out_path_png = os.path.join(args.out_dir, f"{basename}_prob.png")
        Image.fromarray((prob_mask * 255).astype(np.uint8)).save(prob_out_path_png)
        
        vis_out_path = os.path.join(args.out_dir, f"{basename}_vis.png")
        green_channel = img[:, :, 1]
        visualize_results(
            img, green_channel, fov_mask, label_map, gt_mask, prob_mask, pred_mask, vis_out_path
        )
        
        # Metrics
        if has_gt and gt_mask is not None:
            metrics = pixel_metrics(pred_mask, gt_mask, fov_mask, prob_mask)
            metrics["image_name"] = basename
            metrics["threshold"] = threshold
            metrics["inference_time"] = inference_time
            all_metrics.append(metrics)
            
    if all_metrics:
        # Save CSV
        csv_path = os.path.join(args.out_dir, "metrics.csv")
        fieldnames = ["image_name", "dice", "sensitivity", "specificity", "accuracy", "precision", "auc", "threshold", "inference_time"]
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for m in all_metrics:
                # Filter out any extra keys just in case
                row = {k: m[k] for k in fieldnames if k in m}
                writer.writerow(row)
                
        # Aggregate JSON
        agg_metrics = {}
        for metric_name in ["dice", "sensitivity", "specificity", "accuracy", "precision", "auc"]:
            values = [m[metric_name] for m in all_metrics if metric_name in m]
            agg_metrics[f"mean_{metric_name}"] = float(np.mean(values))
            agg_metrics[f"std_{metric_name}"] = float(np.std(values))
            print(f"Mean {metric_name.capitalize()}: {agg_metrics[f'mean_{metric_name}']:.4f} ± {agg_metrics[f'std_{metric_name}']:.4f}")
            
        json_path = os.path.join(args.out_dir, "aggregate_metrics.json")
        with open(json_path, 'w') as f:
            json.dump(agg_metrics, f, indent=4)
            
        print(f"Metrics saved to {csv_path} and {json_path}")
    else:
        print("No ground truth masks available for this split. Inference completed without metrics.")

if __name__ == "__main__":
    main()
