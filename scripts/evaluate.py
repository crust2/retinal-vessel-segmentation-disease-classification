import argparse
import yaml
import torch
import json
import pandas as pd
from tqdm import tqdm
from src.dataset import RetinalDataset
from src.models.hybrid_model import HybridVesselSegmentationModel
from src.reconstruction import reconstruct_mask, binarize
from src.metrics import pixel_metrics
from src.visualization import visualize_results
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    dataset = RetinalDataset(config, split=args.split)
    
    if len(dataset) > 0:
        node_feat_dim = dataset[0]["x"].shape[1]
    else:
        node_feat_dim = 19
        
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
    
    os.makedirs("outputs/metrics", exist_ok=True)
    os.makedirs("outputs/visualizations", exist_ok=True)
    
    results = []
    
    with torch.no_grad():
        for i in tqdm(range(len(dataset)), desc="Evaluating"):
            data = dataset[i]
            x = data["x"].to(device)
            edge_index = data["edge_index"].to(device)
            pos = data["pos"].to(device)
            
            node_probs = model.predict_proba(x, edge_index, pos).cpu().numpy()
            prob_mask = reconstruct_mask(node_probs, data["label_map"])
            pred_mask = binarize(prob_mask, threshold=config["inference"]["binarize_threshold"])
            
            if data.get("has_gt", True):
                metrics = pixel_metrics(pred_mask, data["gt_mask"], data["fov_mask"], prob_mask)
                metrics["image"] = os.path.basename(data["image_path"])
                results.append(metrics)
            else:
                metrics = {"image": os.path.basename(data["image_path"])}
                print(f"Warning: Ground truth unavailable for {metrics['image']}, skipping quantitative evaluation.")
            
            visualize_results(
                data["original_image"],
                data["original_image"][:, :, 1],
                data["fov_mask"],
                data["label_map"],
                data["gt_mask"],
                None, # Oracle mask is skipped for brevity in testing
                prob_mask,
                pred_mask,
                os.path.join("outputs/visualizations", f"{metrics['image']}_eval.png")
            )
            
    if len(results) > 0 and "dice" in results[0]:
        df = pd.DataFrame(results)
        df.to_csv("outputs/metrics/test_metrics.csv", index=False)
        
        summary = df.mean(numeric_only=True).to_dict()
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                print(f"{col}: {df[col].mean():.4f} ± {df[col].std():.4f}")
    else:
        print("\nNo quantitative metrics available because ground truth masks were missing.")
        summary = {}
            
    with open("outputs/metrics/test_summary.json", 'w') as f:
        json.dump(summary, f, indent=4)
        
if __name__ == "__main__":
    main()
