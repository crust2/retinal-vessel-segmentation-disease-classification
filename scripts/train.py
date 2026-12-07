import argparse
import yaml
import torch
from torch.optim import AdamW
from src.dataset import RetinalDataset
from src.models.hybrid_model import HybridVesselSegmentationModel
from src.training.trainer import Trainer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config yaml")
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_dataset = RetinalDataset(config, split="train")
    val_dataset = RetinalDataset(config, split="val")
    
    # Custom loop without PyG DataLoader to process each graph individually
    # Option A per-graph loop is used.
    
    # We must determine F
    if len(train_dataset) > 0:
        sample = train_dataset[0]
        node_feat_dim = sample["x"].shape[1]
    else:
        node_feat_dim = 19 if config["graph"]["use_frangi"] else 17
        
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
    
    optimizer = AdamW(model.parameters(), lr=config["training"]["learning_rate"], weight_decay=config["training"]["weight_decay"])
    
    trainer = Trainer(model, optimizer, config, device)
    
    trainer.fit(train_dataset, val_dataset, config["training"]["num_epochs"])

if __name__ == "__main__":
    main()
