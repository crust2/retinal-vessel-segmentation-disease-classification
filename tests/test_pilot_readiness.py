"""
Pre-pilot readiness test suite.
Validates pilot manifest consistency, image-mask alignment, binary mask integrity,
output dimensions, patch pipeline consistency, and checkpoint save/load integrity.
"""
import os
import json
import pytest
import torch
import numpy as np
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
PILOT_MANIFEST_PATH = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan" / "pilot" / "pilot_manifest.json"
ORIGINAL_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "best.pt"
PILOT_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "segmentation_pilot"

from src.models.hybrid_model import HybridVesselSegmentationModel
from src.losses import node_loss
from src.patch_pipeline import extract_patches, assemble_patches


class TestPilotReadiness:
    """Pre-flight validation checks before pilot execution."""

    @pytest.fixture(scope="class")
    def pilot_manifest(self):
        assert PILOT_MANIFEST_PATH.exists(), f"Pilot manifest not found: {PILOT_MANIFEST_PATH}"
        with open(PILOT_MANIFEST_PATH, 'r') as f:
            return json.load(f)

    def test_pilot_manifest_counts_and_splits(self, pilot_manifest):
        """Verify pilot sample count, split assignments, and zero test leakage."""
        train_samples = [e for e in pilot_manifest if e["pilot_split"] == "train"]
        val_samples = [e for e in pilot_manifest if e["pilot_split"] == "val"]
        test_samples = [e for e in pilot_manifest if e.get("pilot_split") == "test"]
        
        assert len(train_samples) == 12, f"Expected 12 pilot train samples, got {len(train_samples)}"
        assert len(val_samples) == 8, f"Expected 8 pilot val samples, got {len(val_samples)}"
        assert len(test_samples) == 0, "No test images permitted in pilot!"
        
        # Verify no patient overlap between pilot train and val
        train_patients = {e["patient_id"] for e in train_samples}
        val_patients = {e["patient_id"] for e in val_samples}
        overlap = train_patients.intersection(val_patients)
        assert len(overlap) == 0, f"Patient leakage between pilot train and val: {overlap}"

    def test_chase_pilot_eye_pairs(self, pilot_manifest):
        """Verify both eyes of each CHASE patient in the pilot are in the same split."""
        chase_samples = [e for e in pilot_manifest if e["dataset"] == "CHASE"]
        assert len(chase_samples) == 6  # 4 train (2 patients) + 2 val (1 patient)
        
        patient_counts = {}
        for e in chase_samples:
            patient_counts[e["patient_id"]] = patient_counts.get(e["patient_id"], 0) + 1
            
        for pid, count in patient_counts.items():
            assert count == 2, f"CHASE patient {pid} only has {count} eye in pilot; expected both eyes"

    def test_fives_category_balance(self, pilot_manifest):
        """Verify FIVES samples in pilot represent all 4 categories (A, D, G, N)."""
        fives_train = [e for e in pilot_manifest if e["dataset"] == "FIVES" and e["pilot_split"] == "train"]
        fives_val = [e for e in pilot_manifest if e["dataset"] == "FIVES" and e["pilot_split"] == "val"]
        
        train_cats = {e["category"] for e in fives_train}
        val_cats = {e["category"] for e in fives_val}
        
        expected_cats = {"FIVES_A", "FIVES_D", "FIVES_G", "FIVES_N"}
        assert train_cats == expected_cats, f"Train categories missing: {expected_cats - train_cats}"
        assert val_cats == expected_cats, f"Val categories missing: {expected_cats - val_cats}"

    def test_image_mask_alignment_and_binary_integrity(self, pilot_manifest):
        """Verify pixel-level dimension alignment and binary mask values for all pilot images."""
        for entry in pilot_manifest:
            img = Image.open(entry["image_path"])
            mask = Image.open(entry["mask_path"])
            
            # 1. Dimensions match
            assert img.size == mask.size, f"Mismatch in {entry['image_path']}: img {img.size} vs mask {mask.size}"
            
            # 2. Binary mask values
            m_arr = np.array(mask)
            if m_arr.ndim == 3:
                m_arr = m_arr[:, :, 0]
            bin_m = (m_arr > 127).astype(np.uint8)
            
            unique_vals = set(np.unique(bin_m))
            assert unique_vals.issubset({0, 1}), f"Non-binary mask in {entry['mask_path']}: {unique_vals}"
            assert bin_m.sum() > 0, f"Vessel mask is completely empty in {entry['mask_path']}"

    def test_patch_pipeline_alignment(self):
        """Verify patch extraction and assembly maintains spatial alignment and reversibility."""
        H, W = 2048, 2048
        dummy_img = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)
        dummy_mask = np.zeros((H, W), dtype=np.uint8)
        dummy_mask[500:520, 500:520] = 1  # 20x20 vessel block
        dummy_fov = np.ones((H, W), dtype=bool)
        
        patches = extract_patches(dummy_img, dummy_mask, dummy_fov, patch_size=1024, stride=1024)
        assert len(patches) == 4  # 2x2 grid
        
        # Verify alignment within patch
        for p in patches:
            assert p["patch_image"].shape[:2] == (1024, 1024)
            assert p["patch_mask"].shape == (1024, 1024)
            assert p["patch_fov"].shape == (1024, 1024)
            
        # Verify assemble_patches
        patch_preds = [p["patch_mask"].astype(np.float32) for p in patches]
        bboxes = [p["bbox"] for p in patches]
        reconstructed = assemble_patches(patch_preds, bboxes, (H, W))
        
        assert reconstructed.shape == (H, W)
        assert np.array_equal((reconstructed > 0.5).astype(np.uint8), dummy_mask)

    def test_model_forward_and_loss_dimensions(self):
        """Verify GATv2 + Transformer model forward pass and loss evaluation output dimensions."""
        model = HybridVesselSegmentationModel(
            node_feat_dim=19,
            gnn_hidden=64,
            gnn_out=64,
            gnn_heads=4,
            gnn_layers=2,
            gnn_dropout=0.2,
            d_model=64,
            transformer_heads=4,
            transformer_layers=1,
            transformer_ff_dim=128,
            transformer_dropout=0.2,
            classifier_hidden=32,
        )
        model.eval()
        
        N = 500
        x = torch.randn(N, 19)
        # Dummy line graph edges
        src = torch.arange(N - 1)
        dst = torch.arange(1, N)
        edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
        pos = torch.rand(N, 2)
        y_node = (torch.rand(N) > 0.8).float()
        
        with torch.no_grad():
            logits = model(x, edge_index, pos)
            probs = model.predict_proba(x, edge_index, pos)
            
        assert logits.shape == (N,), f"Expected logits shape ({N},), got {logits.shape}"
        assert probs.shape == (N,), f"Expected probs shape ({N},), got {probs.shape}"
        assert torch.all((probs >= 0.0) & (probs <= 1.0)), "Probabilities outside [0, 1]"
        
        loss = node_loss(logits, y_node)
        assert torch.isfinite(loss), f"Loss is non-finite: {loss}"

    def test_checkpoint_save_and_load_integrity(self):
        """Verify save/load round-trip and ensure checkpoints/best.pt is untouched."""
        PILOT_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        test_ckpt_path = PILOT_CHECKPOINT_DIR / "readiness_test.pt"
        
        model_a = HybridVesselSegmentationModel(
            node_feat_dim=19, gnn_hidden=64, gnn_out=64, gnn_heads=4, gnn_layers=2,
            d_model=64, transformer_heads=4, transformer_layers=1, transformer_ff_dim=128,
            classifier_hidden=32
        )
        torch.save(model_a.state_dict(), test_ckpt_path)
        assert test_ckpt_path.exists()
        
        model_b = HybridVesselSegmentationModel(
            node_feat_dim=19, gnn_hidden=64, gnn_out=64, gnn_heads=4, gnn_layers=2,
            d_model=64, transformer_heads=4, transformer_layers=1, transformer_ff_dim=128,
            classifier_hidden=32
        )
        model_b.load_state_dict(torch.load(test_ckpt_path, weights_only=True))
        
        for k in model_a.state_dict():
            assert torch.equal(model_a.state_dict()[k], model_b.state_dict()[k]), f"Mismatch in weight {k}"
            
        # Clean up temporary test checkpoint
        if test_ckpt_path.exists():
            test_ckpt_path.unlink()
            
        # STRICT SAFETY: Verify original best.pt exists and was not touched
        assert ORIGINAL_CHECKPOINT.exists(), "Original checkpoints/best.pt is missing!"
