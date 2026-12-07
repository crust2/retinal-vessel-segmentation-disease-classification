"""
Inference script for ODIR-5K competition test set (1,000 unannotated images).
Outputs: outputs/disease_full_data/competition_test_predictions.csv
Explicitly marks that these images have no ground-truth labels and are unscored.
"""

import os
import sys
import json
import time
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
sys.path.insert(0, str(PROJECT_ROOT))

from src.disease.model import PairedEyeClassifier
from src.disease.transforms import get_val_transforms
from src.disease import CATEGORIES, CATEGORY_NAMES

TEST_IMAGE_DIR = Path(r"D:\aiml\archive\ODIR-5K\ODIR-5K\Testing Images")
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "disease_full_data"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "disease" / "best.pt"

def run_competition_test_predictions(batch_size: int = 32):
    print("=" * 80)
    print("PREDICTING ON ODIR-5K UNLABELED COMPETITION TEST SET")
    print("=" * 80)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Group images by patient ID
    # Filenames in Testing Images are typically: {ID}_left.jpg, {ID}_right.jpg
    test_files = sorted(list(TEST_IMAGE_DIR.glob("*.jpg")))
    print(f"Found {len(test_files)} testing image files on disk.")

    patients = {}
    for f in test_files:
        stem = f.stem
        # e.g., 1000_left.jpg or 937_right.jpg
        parts = stem.split("_")
        pid = parts[0]
        side = parts[1].lower() if len(parts) > 1 else "unknown"
        patients.setdefault(pid, {})[side] = f

    print(f"Grouped into {len(patients)} testing patient pairs.")

    # 2. Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = PairedEyeClassifier(
        encoder_name="efficientnet_b0",
        pretrained=False,
        encoder_dim=1280,
        fusion_dim=512,
        num_classes=8,
        dropout=0.3
    ).to(device)

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()
    print(f"Loaded checkpoint: {CHECKPOINT_PATH}")

    # 3. Transform & Inference
    transform = get_val_transforms(224)
    results = []

    t0 = time.time()
    for pid, eye_dict in patients.items():
        left_path = eye_dict.get("left")
        right_path = eye_dict.get("right")

        if left_path and left_path.exists():
            left_img = Image.open(left_path).convert("RGB")
        else:
            left_img = Image.new("RGB", (224, 224), (0, 0, 0))

        if right_path and right_path.exists():
            right_img = Image.open(right_path).convert("RGB")
        else:
            right_img = Image.new("RGB", (224, 224), (0, 0, 0))

        left_t = transform(left_img).unsqueeze(0).to(device)
        right_t = transform(right_img).unsqueeze(0).to(device)

        with torch.no_grad():
            probs = model.predict_proba(left_t, right_t).cpu().numpy()[0]

        row = {
            "patient_id": pid,
            "has_left_image": left_path is not None,
            "has_right_image": right_path is not None,
            "has_ground_truth": False,
            "evaluation_status": "Unlabeled competition test image — model inference only, unscored",
        }
        for i, cat in enumerate(CATEGORIES):
            row[f"prob_{cat}"] = round(float(probs[i]), 4)
            row[f"pred_{cat}"] = int(probs[i] >= 0.50)

        results.append(row)

    elapsed = time.time() - t0
    print(f"Completed predictions for {len(results)} competition test patients in {elapsed:.2f}s ({elapsed/len(results)*1000:.1f}ms/patient)")

    # 4. Save results
    df_out = pd.DataFrame(results)
    csv_out = OUTPUT_DIR / "competition_test_predictions.csv"
    json_out = OUTPUT_DIR / "competition_test_predictions.json"

    df_out.to_csv(csv_out, index=False)
    with open(json_out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved competition test predictions to: {csv_out} and {json_out}")

if __name__ == "__main__":
    run_competition_test_predictions()
