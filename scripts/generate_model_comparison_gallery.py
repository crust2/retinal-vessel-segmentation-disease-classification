"""
Generate Multi-Model Comparison Gallery for Retinal Vessel Segmentation.
Produces high-resolution 6-panel comparison figures showing:
1. Original RGB Fundus
2. Ground Truth Mask (or FOV)
3. Baseline GNN Prediction (tau=0.70)
4. Champion GVRF Refinement Prediction (tau=0.60)
5. CNN Refinement Head Prediction (tau=0.70)
6. Error Overlay Map (TP=Green, FP=Red, FN=Blue)

Covers representative images across all 5 datasets:
- DRIVE
- CHASE_DB1
- FIVES
- HRF
- STARE
"""
import os
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid_model import HybridVesselSegmentationModel
from src.reconstruction import reconstruct_mask, binarize
from src.refinement import extract_vessel_guide, refine_probability_map
from src.refinement_cnn import ResidualCNNRefinementHead

CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "multidataset"
OUT_DIR = PROJECT_ROOT / "outputs" / "segmentation_multidataset" / "gallery_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def create_error_overlay(img: np.ndarray, gt: np.ndarray, pred: np.ndarray, fov: np.ndarray) -> np.ndarray:
    H, W = gt.shape[:2]
    overlay = np.zeros((H, W, 3), dtype=np.uint8)
    if img is not None and img.ndim == 3 and img.shape[:2] == (H, W):
        gray = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]).astype(np.uint8)
        gray = (gray * 0.4).astype(np.uint8)
        overlay = np.stack([gray] * 3, axis=-1)

    tp = (pred == 1) & (gt == 1) & fov
    fp = (pred == 1) & (gt == 0) & fov
    fn = (pred == 0) & (gt == 1) & fov

    overlay[tp] = [40, 220, 40]    # Green: TP
    overlay[fp] = [230, 40, 40]    # Red: FP
    overlay[fn] = [40, 100, 240]   # Blue: FN
    overlay[~fov] = [0, 0, 0]
    return overlay


def generate_gallery():
    device = torch.device("cpu")
    print("=" * 80)
    print("GENERATING MULTI-MODEL COMPARISON GALLERY ACROSS ALL 5 DATASETS")
    print("=" * 80)

    # 1. Load Baseline GNN
    gnn_ckpt = PROJECT_ROOT / "checkpoints" / "segmentation_multidataset" / "best.pt"
    gnn_model = HybridVesselSegmentationModel(
        node_feat_dim=19, gnn_hidden=64, gnn_out=64, gnn_heads=4, gnn_layers=2, gnn_dropout=0.2,
        d_model=64, transformer_heads=4, transformer_layers=1, transformer_ff_dim=128, transformer_dropout=0.2,
        classifier_hidden=32
    ).to(device)
    gnn_model.load_state_dict(torch.load(gnn_ckpt, map_location=device, weights_only=True))
    gnn_model.eval()

    # 2. Load CNN Refinement Head
    cnn_ckpt = PROJECT_ROOT / "checkpoints" / "segmentation_multidataset" / "cnn_refinement_best.pt"
    cnn_head = ResidualCNNRefinementHead(in_channels=2, hidden_channels=16).to(device)
    cnn_head.load_state_dict(torch.load(cnn_ckpt, map_location=device, weights_only=True))
    cnn_head.eval()

    # Representative samples per dataset
    samples = [
        # DRIVE (with GT from training/val or test)
        ("DRIVE", CACHE_DIR / "val" / "DRIVE_21_training.pt", "DRIVE (Sample 21_training)"),
        ("DRIVE", CACHE_DIR / "test" / "DRIVE_01_test.pt", "DRIVE (Sample 01_test, Unlabeled Test)"),
        # CHASE_DB1
        ("CHASE", CACHE_DIR / "test" / "CHASE_test_01_test.pt", "CHASE_DB1 (Sample Image_01L)"),
        ("CHASE", CACHE_DIR / "test" / "CHASE_test_07_test.pt", "CHASE_DB1 (Sample Image_07L)"),
        # FIVES
        ("FIVES", CACHE_DIR / "test" / "FIVES_test_100_D.pt", "FIVES (Sample 100_D, Diabetic Retinopathy)"),
        ("FIVES", CACHE_DIR / "test" / "FIVES_test_131_G.pt", "FIVES (Sample 131_G, Glaucoma)"),
        # HRF
        ("HRF", CACHE_DIR / "test" / "HRF_13_dr.pt", "HRF (Sample 13_dr, Diabetic Retinopathy)"),
        ("HRF", CACHE_DIR / "test" / "HRF_14_g.pt", "HRF (Sample 14_g, Glaucoma)"),
        # STARE
        ("STARE", CACHE_DIR / "test" / "STARE_im0001.pt", "STARE (Sample im0001, Challenging External)"),
        ("STARE", CACHE_DIR / "test" / "STARE_im0236.pt", "STARE (Sample im0236, Normal Retina)"),
    ]

    manifest = []

    for ds, path, title in samples:
        if not path.exists():
            print(f"Skipping {path.name} (not found)")
            continue

        data = torch.load(path, weights_only=False)
        orig_img = data["original_image"]
        fov_mask = data["fov_mask"].astype(bool)
        gt_mask = data.get("gt_mask")
        has_gt = data.get("has_gt", False) and gt_mask is not None

        # 1. Baseline GNN inference
        with torch.no_grad():
            x = data["x"].to(device)
            edge_index = data["edge_index"].to(device)
            pos = data["pos"].to(device)
            probs = gnn_model.predict_proba(x, edge_index, pos).cpu().numpy()

        p_base = reconstruct_mask(probs, data["label_map"])
        p_base[~fov_mask] = 0.0
        bin_base = binarize(p_base, 0.70)

        # 2. GVRF Refinement inference
        p_gvrf = refine_probability_map(p_base, orig_img, fov_mask, r=6, eps=0.001, blend_weight=1.0)
        bin_gvrf = binarize(p_gvrf, 0.60)

        # 3. CNN Refinement inference
        guide = extract_vessel_guide(orig_img)
        with torch.no_grad():
            g_t = torch.from_numpy(guide).unsqueeze(0).unsqueeze(0).to(device)
            p_t = torch.from_numpy(p_base).unsqueeze(0).unsqueeze(0).to(device)
            p_cnn_t, _ = cnn_head(g_t, p_t)
            p_cnn = p_cnn_t.squeeze().cpu().numpy()
            p_cnn[~fov_mask] = 0.0
        bin_cnn = binarize(p_cnn, 0.70)

        # 4. Error Map for Champion Model (GVRF)
        if has_gt:
            err_map = create_error_overlay(orig_img, gt_mask, bin_gvrf, fov_mask)
        else:
            # For unlabeled test images, display GVRF green overlay
            H, W = orig_img.shape[:2]
            err_map = orig_img.copy()
            err_map[bin_gvrf == 1] = [40, 220, 40]

        # Plot 6-panel comparison
        fig, axes = plt.subplots(1, 6, figsize=(24, 4.5))

        axes[0].imshow(orig_img)
        axes[0].set_title("1. Original Fundus RGB", fontsize=11, fontweight="bold")
        axes[0].axis("off")

        if has_gt:
            axes[1].imshow(gt_mask, cmap="gray")
            axes[1].set_title("2. Ground Truth Mask", fontsize=11, fontweight="bold")
        else:
            axes[1].imshow(fov_mask, cmap="gray")
            axes[1].set_title("2. FOV Mask (Unlabeled Test)", fontsize=11, fontweight="bold")
        axes[1].axis("off")

        axes[2].imshow(bin_base, cmap="gray")
        axes[2].set_title("3. Baseline GNN (tau=0.70)", fontsize=11, fontweight="bold")
        axes[2].axis("off")

        axes[3].imshow(bin_gvrf, cmap="gray")
        axes[3].set_title("4. Champion GVRF (tau=0.60)", fontsize=11, fontweight="bold", color="darkgreen")
        axes[3].axis("off")

        axes[4].imshow(bin_cnn, cmap="gray")
        axes[4].set_title("5. CNN Refinement (tau=0.70)", fontsize=11, fontweight="bold")
        axes[4].axis("off")

        axes[5].imshow(err_map)
        if has_gt:
            axes[5].set_title("6. Error Map (G:TP, R:FP, B:FN)", fontsize=11, fontweight="bold")
        else:
            axes[5].set_title("6. Final Vessel Overlay", fontsize=11, fontweight="bold")
        axes[5].axis("off")

        plt.suptitle(f"Model Comparison: {title}", fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout()

        out_name = f"comparison_{ds}_{path.stem}.png"
        out_path = OUT_DIR / out_name
        plt.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close()

        manifest.append({
            "dataset": ds,
            "sample": path.stem,
            "title": title,
            "file": out_name,
            "has_gt": has_gt
        })
        print(f"  Generated {out_name} for {title}")

    manifest_path = OUT_DIR / "comparison_manifest.json"
    import json
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved {len(manifest)} comparison panels to {OUT_DIR}")


if __name__ == "__main__":
    generate_gallery()
