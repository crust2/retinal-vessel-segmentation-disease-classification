import torch
import os
import json
import yaml
import matplotlib.pyplot as plt
from tqdm import tqdm
from ..losses import node_loss
import numpy as np

class Trainer:
    def __init__(self, model, optimizer, config, device):
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.device = device
        
        self.lambda_bce = config["loss"]["lambda_bce"]
        self.lambda_dice = config["loss"]["lambda_dice"]
        self.dice_smooth = config["loss"]["dice_smooth"]
        self.max_pos_weight = config["loss"]["max_pos_weight"]
        
        self.checkpoint_dir = config["training"]["checkpoint_dir"]
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        self.best_val_loss = float('inf')
        self.history = {"train_loss": [], "val_loss": []}
        
    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0
        
        for data in tqdm(dataloader, desc="Training"):
            x = data["x"].to(self.device)
            edge_index = data["edge_index"].to(self.device)
            pos = data["pos"].to(self.device)
            y_node = data["y_node"].to(self.device)
            
            self.optimizer.zero_grad()
            
            logits = self.model(x, edge_index, pos)
            loss = node_loss(
                logits, y_node, 
                lambda_bce=self.lambda_bce, 
                lambda_dice=self.lambda_dice,
                smooth=self.dice_smooth,
                max_pos_weight=self.max_pos_weight
            )
            
            if not torch.isnan(loss) and not torch.isinf(loss):
                loss.backward()
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                total_loss += loss.item()
            
        return total_loss / max(len(dataloader), 1)
        
    def val_epoch(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for data in tqdm(dataloader, desc="Validation"):
                x = data["x"].to(self.device)
                edge_index = data["edge_index"].to(self.device)
                pos = data["pos"].to(self.device)
                y_node = data["y_node"].to(self.device)
                
                logits = self.model(x, edge_index, pos)
                loss = node_loss(
                    logits, y_node, 
                    lambda_bce=self.lambda_bce, 
                    lambda_dice=self.lambda_dice,
                    smooth=self.dice_smooth,
                    max_pos_weight=self.max_pos_weight
                )
                
                if not torch.isnan(loss) and not torch.isinf(loss):
                    total_loss += loss.item()
                    
        return total_loss / max(len(dataloader), 1)

    def fit(self, train_loader, val_loader, num_epochs):
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.val_epoch(val_loader)
            
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            
            print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")
            
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                torch.save(self.model.state_dict(), os.path.join(self.checkpoint_dir, "best.pt"))
                print(f"  -> Saved new best model (val_loss: {val_loss:.4f})")
                
            # Save last model
            torch.save(self.model.state_dict(), os.path.join(self.checkpoint_dir, "last.pt"))
            
            with open(os.path.join(self.checkpoint_dir, "history.json"), "w") as f:
                json.dump(self.history, f)
            
            with open(os.path.join(self.checkpoint_dir, "config.yaml"), "w") as f:
                yaml.dump(self.config, f)
                
            plt.figure(figsize=(10, 5))
            plt.plot(self.history["train_loss"], label="Train Loss")
            plt.plot(self.history["val_loss"], label="Val Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()
            plt.title("Loss Curves")
            plt.savefig(os.path.join(self.checkpoint_dir, "loss_curves.png"))
            plt.close()
