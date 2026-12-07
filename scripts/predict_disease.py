"""Inference script for ODIR-5K disease classification.

Predicts disease categories for a pair of fundus images (left + right eye).

Usage:
    python scripts/predict_disease.py --left path/to/left.jpg --right path/to/right.jpg
    python scripts/predict_disease.py --left path/to/left.jpg --right path/to/right.jpg --config configs/odir5k.yaml
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.disease.model import PairedEyeClassifier
from src.disease.transforms import get_val_transforms
from src.disease import CATEGORIES, CATEGORY_NAMES


def main():
    parser = argparse.ArgumentParser(description="Predict disease categories for paired fundus images")
    parser.add_argument("--left", type=str, required=True, help="Path to left-eye fundus image")
    parser.add_argument("--right", type=str, required=True, help="Path to right-eye fundus image")
    parser.add_argument("--config", type=str, default="configs/odir5k.yaml", help="Config path")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path")
    parser.add_argument("--thresholds", type=str, default=None,
                        help="Path to JSON with per-category thresholds (from evaluation)")
    parser.add_argument("--output", type=str, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device(
        config["runtime"]["device"] if torch.cuda.is_available() else "cpu"
    )

    # Load thresholds
    if args.thresholds:
        with open(args.thresholds, "r") as f:
            thresholds_data = json.load(f)
        if "optimal_thresholds" in thresholds_data:
            thresholds = thresholds_data["optimal_thresholds"]
        else:
            thresholds = thresholds_data
    else:
        default_t = config["evaluation"]["default_threshold"]
        thresholds = {cat: default_t for cat in CATEGORIES}

    # Load model
    checkpoint_path = args.checkpoint or str(
        Path(config["training"]["checkpoint_dir"]) / "best.pt"
    )

    model = PairedEyeClassifier(
        encoder_name=config["model"]["encoder"],
        pretrained=False,
        encoder_dim=config["model"]["encoder_dim"],
        fusion_dim=config["model"]["fusion_dim"],
        num_classes=config["model"]["num_classes"],
        dropout=config["model"]["dropout"],
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Load and transform images
    transform = get_val_transforms(config["training"]["image_size"])

    try:
        left_img = Image.open(args.left).convert("RGB")
    except Exception as e:
        print(f"ERROR: Failed to load left-eye image from '{args.left}': {e}")
        sys.exit(1)

    try:
        right_img = Image.open(args.right).convert("RGB")
    except Exception as e:
        print(f"ERROR: Failed to load right-eye image from '{args.right}': {e}")
        sys.exit(1)

    left_tensor = transform(left_img).unsqueeze(0).to(device)
    right_tensor = transform(right_img).unsqueeze(0).to(device)

    # Predict
    start_time = time.time()
    with torch.no_grad():
        probs = model.predict_proba(left_tensor, right_tensor)
    inference_time = time.time() - start_time

    probs = probs.cpu().numpy()[0]

    # Format results
    results = {
        "left_image": args.left,
        "right_image": args.right,
        "predictions": {},
        "inference_time_ms": round(inference_time * 1000, 1),
        "disclaimer": "These predictions are research outputs and NOT a clinical diagnosis.",
    }

    print("\n" + "=" * 60)
    print("ODIR-5K Disease Classification Results")
    print("=" * 60)
    print(f"\nLeft eye:  {args.left}")
    print(f"Right eye: {args.right}")
    print(f"\n{'Category':<6} {'Disease':<45} {'Score':>6} {'Positive?':>10}")
    print("-" * 70)

    for i, cat in enumerate(CATEGORIES):
        score = float(probs[i])
        threshold = thresholds[cat]
        positive = score >= threshold

        results["predictions"][cat] = {
            "name": CATEGORY_NAMES[cat],
            "score": round(score, 4),
            "threshold": threshold,
            "positive": positive,
        }

        marker = "  [YES]" if positive else ""
        print(f"{cat:<6} {CATEGORY_NAMES[cat]:<45} {score:>6.4f} {marker:>10}")

    print("-" * 70)
    print(f"Inference time: {inference_time * 1000:.1f}ms")
    print("\n[DISCLAIMER] These predictions are for research purposes only.")
    print("  They are NOT a substitute for professional medical diagnosis.\n")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
