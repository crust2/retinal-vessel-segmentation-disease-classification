import argparse
import yaml
import torch
import numpy as np
import os
import json
import time
from PIL import Image
from src.preprocessing import preprocess_fundus_image
from src.graph_construction import generate_superpixels, extract_node_features, build_candidate_edges
from src.models.hybrid_model import HybridVesselSegmentationModel
from src.reconstruction import reconstruct_mask, binarize
from src.visualization import visualize_results
from src.metrics import pixel_metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", dest="out_dir", default="outputs/predictions")
    parser.add_argument("--mask", default=None, help="Optional ground truth mask")
    parser.add_argument("--fov", default=None, help="Optional FOV mask")
    parser.add_argument("--threshold", type=float, default=None, help="Prediction threshold")
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    threshold = args.threshold if args.threshold is not None else config["inference"]["binarize_threshold"]
    device = torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    
    start_time = time.time()
    
    # 2. Load the input retinal image
    img = np.array(Image.open(args.image))
    if img.ndim == 2:
        img = np.stack([img]*3, axis=-1)
    elif img.shape[2] > 3:
        img = img[:, :, :3]
        
    # Auto-discover mask and FOV if not provided (DRIVE heuristic)
    mask_path = args.mask
    fov_path = args.fov
    
    if mask_path is None:
        cand1 = args.image.replace("images", "1st_manual").replace("_training.tif", "_manual1.gif")
        cand2 = args.image.replace("images", "1st_manual").replace("_test.tif", "_manual1.gif")
        if os.path.exists(cand1): mask_path = cand1
        elif os.path.exists(cand2): mask_path = cand2
            
    if fov_path is None:
        cand1 = args.image.replace("images", "mask").replace("_training.tif", "_training_mask.gif")
        cand2 = args.image.replace("images", "mask").replace("_test.tif", "_test_mask.gif")
        if os.path.exists(cand1): fov_path = cand1
        elif os.path.exists(cand2): fov_path = cand2

    fov_mask = None
    if fov_path and os.path.exists(fov_path):
        fov_mask = np.array(Image.open(fov_path))
        fov_mask = (fov_mask > 127).astype(bool)
    else:
        fov_mask = np.ones(img.shape[:2], dtype=bool)
        
    gt_mask = None
    if mask_path and os.path.exists(mask_path):
        gt_mask = np.array(Image.open(mask_path))
        gt_mask = (gt_mask > 127).astype(bool)
        
    # 3. Apply preprocessing
    processed, fov_mask = preprocess_fundus_image(
        img, fov_mask, 
        clahe_clip_limit=config["preprocessing"]["clahe_clip_limit"],
        clahe_tile_grid_size=tuple(config["preprocessing"]["clahe_tile_grid_size"]),
        apply_denoise=config["preprocessing"]["apply_denoise"]
    )
    
    # 4. Generate SLIC and features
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
    
    node_feat_dim = x.shape[1]
    
    # 5. Run Model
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
    
    with torch.no_grad():
        x_t = torch.from_numpy(x).float().to(device)
        edge_index_t = torch.from_numpy(edge_index).long().to(device)
        pos_t = torch.from_numpy(pos).float().to(device)
        
        node_probs = model.predict_proba(x_t, edge_index_t, pos_t).cpu().numpy()
        
    # 6. Reconstruct probability map
    prob_mask = reconstruct_mask(node_probs, label_map)
    
    # 7. Generate binary mask
    pred_mask = binarize(prob_mask, threshold=threshold)
    
    inference_time = time.time() - start_time
    
    # 8. Save results
    os.makedirs(args.out_dir, exist_ok=True)
    basename = os.path.basename(args.image).split('.')[0]
    
    bin_out_path = os.path.join(args.out_dir, f"{basename}_pred.png")
    Image.fromarray((pred_mask * 255).astype(np.uint8)).save(bin_out_path)
    
    prob_out_path_png = os.path.join(args.out_dir, f"{basename}_prob.png")
    Image.fromarray((prob_mask * 255).astype(np.uint8)).save(prob_out_path_png)
    
    prob_out_path_npy = os.path.join(args.out_dir, f"{basename}_prob.npy")
    np.save(prob_out_path_npy, prob_mask)
    
    slic_out_path_npy = os.path.join(args.out_dir, f"{basename}_slic.npy")
    np.save(slic_out_path_npy, label_map)
    
    # 9. Save visualizations
    vis_out_path = os.path.join(args.out_dir, f"{basename}_vis.png")
    
    green_channel = img[:, :, 1]
    visualize_results(
        img, green_channel, fov_mask, label_map, gt_mask, prob_mask, pred_mask, vis_out_path
    )
    
    # 10. Metrics
    metrics = None
    if gt_mask is not None:
        metrics = pixel_metrics(pred_mask, gt_mask, fov_mask, prob_mask)
        metrics_out_path = os.path.join(args.out_dir, f"{basename}_metrics.json")
        with open(metrics_out_path, 'w') as f:
            json.dump(metrics, f, indent=4)
            
    # Metadata
    metadata = {
        "image_path": args.image,
        "checkpoint": args.checkpoint,
        "image_dimensions": list(img.shape),
        "n_superpixels": int(n_nodes),
        "n_graph_nodes": int(n_nodes),
        "n_graph_edges": int(edge_index.shape[1]),
        "threshold": float(threshold),
        "inference_time_seconds": float(inference_time)
    }
    meta_out_path = os.path.join(args.out_dir, f"{basename}_metadata.json")
    with open(meta_out_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"--- Inference Complete ---")
    print(f"Input image: {args.image}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Image dimensions: {img.shape}")
    print(f"Number of valid superpixels: {n_nodes}")
    print(f"Number of graph nodes: {n_nodes}")
    print(f"Number of graph edges: {edge_index.shape[1]}")
    print(f"Threshold: {threshold}")
    print(f"Inference time: {inference_time:.2f} seconds")
    print(f"Output directory: {args.out_dir}")
    if metrics:
        print("Metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
    else:
        print("No ground truth mask found. Metrics skipped.")

if __name__ == "__main__":
    main()
