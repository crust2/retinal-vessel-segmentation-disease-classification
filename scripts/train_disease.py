"""Training script for ODIR-5K disease classification.

Usage:
    python scripts/train_disease.py --config configs/odir5k.yaml
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.disease.dataset import (
    ODIR5KDataset,
    load_annotations,
    patient_stratified_split,
    verify_images_exist,
)
from src.disease.model import PairedEyeClassifier
from src.disease.trainer import DiseaseTrainer
from src.disease.transforms import get_train_transforms, get_val_transforms
from src.disease.utils import compute_class_weights
from src.disease import CATEGORIES


def main():
    parser = argparse.ArgumentParser(description="Train ODIR-5K disease classifier")
    parser.add_argument(
        "--config", type=str, default="configs/odir5k.yaml",
        help="Path to configuration YAML"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume training from (e.g. checkpoints/disease/last.pt)"
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override total number of epochs specified in config"
    )
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Set seed
    seed = config["runtime"]["seed"]
    torch.manual_seed(seed)

    device_str = config["runtime"]["device"]
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load and validate annotations
    print("\n=== Loading Annotations ===")
    df = load_annotations(config["dataset"]["excel_path"])
    print(f"Loaded {len(df)} patient records")

    # 2. Verify images exist
    print("\n=== Verifying Images ===")
    missing_left, missing_right = verify_images_exist(
        df, config["dataset"]["train_image_dir"]
    )
    if missing_left or missing_right:
        print(f"ERROR: Missing {len(missing_left)} left, {len(missing_right)} right images")
        sys.exit(1)
    print("All images verified [OK]")

    # 3. Split data
    print("\n=== Splitting Data ===")
    train_df, val_df = patient_stratified_split(
        df, val_ratio=config["dataset"]["val_ratio"], seed=seed
    )
    print(f"Train patients: {len(train_df)}")
    print(f"Val patients:   {len(val_df)}")

    # Report label distribution per split
    print("\nTrain label distribution:")
    for cat in CATEGORIES:
        n = train_df[cat].sum()
        print(f"  {cat}: {n} ({n/len(train_df)*100:.1f}%)")

    print("\nVal label distribution:")
    for cat in CATEGORIES:
        n = val_df[cat].sum()
        print(f"  {cat}: {n} ({n/len(val_df)*100:.1f}%)")

    # 4. Create datasets
    image_size = config["training"]["image_size"]
    train_transforms = get_train_transforms(image_size)
    val_transforms = get_val_transforms(image_size)

    train_dataset = ODIR5KDataset(
        train_df, config["dataset"]["train_image_dir"], transform=train_transforms
    )
    val_dataset = ODIR5KDataset(
        val_df, config["dataset"]["train_image_dir"], transform=val_transforms
    )

    print(f"\nTrain dataset: {len(train_dataset)} samples")
    print(f"Val dataset:   {len(val_dataset)} samples")

    # 5. Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
        drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
    )

    # 6. Create model
    print("\n=== Creating Model ===")
    model = PairedEyeClassifier(
        encoder_name=config["model"]["encoder"],
        pretrained=config["model"]["pretrained"],
        encoder_dim=config["model"]["encoder_dim"],
        fusion_dim=config["model"]["fusion_dim"],
        num_classes=config["model"]["num_classes"],
        dropout=config["model"]["dropout"],
        pretrained_weights_path=config["model"].get("pretrained_weights_path"),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # 7. Loss function with class weights
    if config["training"]["use_class_weights"]:
        pos_weight = compute_class_weights(train_df).to(device)
        print(f"\nClass weights (pos_weight): {pos_weight.tolist()}")
    else:
        pos_weight = None

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # 8. Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    scheduler = None
    if config["training"].get("scheduler") == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            patience=config["training"].get("scheduler_patience", 5),
            factor=config["training"].get("scheduler_factor", 0.5),
        )

    # 9. Train
    trainer = DiseaseTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        checkpoint_dir=config["training"]["checkpoint_dir"],
        categories=CATEGORIES,
        early_stopping_patience=config["training"].get("early_stopping_patience", None),
    )

    # Save config alongside checkpoints
    config_save_path = Path(config["training"]["checkpoint_dir"]) / "config.yaml"
    config_save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_save_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    # Resume from checkpoint if specified
    start_epoch = 1
    if args.resume:
        start_epoch = trainer.resume(args.resume)

    total_epochs = args.epochs if args.epochs is not None else config["training"]["num_epochs"]
    if args.resume and total_epochs < start_epoch:
        print(
            f"Note: Config num_epochs ({total_epochs}) is less than start_epoch ({start_epoch}). "
            f"Setting target total epochs to {start_epoch}."
        )
        total_epochs = start_epoch

    trainer.train(num_epochs=total_epochs, start_epoch=start_epoch)

    print("\nTraining complete. Checkpoints saved to:", config["training"]["checkpoint_dir"])


if __name__ == "__main__":
    main()
