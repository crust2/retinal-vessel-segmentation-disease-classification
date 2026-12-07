"""
Unit and integration tests for split integrity and leakage prevention.
Verifies patient-level independence, FIVES official split preservation,
CHASE subject pair preservation, HRF stratification, STARE held-out status,
and duplicate prevention.
"""
import pytest
import json
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan" / "manifest.json"
SPLIT_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan" / "split_summary.json"


class TestSplitIntegrity:
    """Rigorous split integrity verification."""

    @pytest.fixture(scope="class")
    def manifest(self):
        assert MANIFEST_PATH.exists(), f"Manifest missing: {MANIFEST_PATH}"
        with open(MANIFEST_PATH, 'r') as f:
            return json.load(f)

    @pytest.fixture(scope="class")
    def split_summary(self):
        assert SPLIT_SUMMARY_PATH.exists(), f"Summary missing: {SPLIT_SUMMARY_PATH}"
        with open(SPLIT_SUMMARY_PATH, 'r') as f:
            return json.load(f)

    def test_total_dataset_counts(self, manifest, split_summary):
        """Verify exact counts per dataset and overall."""
        counts = Counter(e["dataset"] for e in manifest)
        assert counts["DRIVE"] == 40
        assert counts["CHASE"] == 28
        assert counts["FIVES"] == 800
        assert counts["HRF"] == 45
        assert counts["STARE"] == 20
        assert len(manifest) == 933

    def test_no_patient_leakage_across_splits(self, manifest):
        """Verify no patient/subject ID appears in more than one split."""
        patient_splits = defaultdict(set)
        for e in manifest:
            patient_splits[e["patient_id"]].add(e["split"])

        leaked_patients = {
            pid: splits for pid, splits in patient_splits.items() if len(splits) > 1
        }
        assert len(leaked_patients) == 0, f"Patient leakage detected: {leaked_patients}"

    def test_chase_subject_pair_integrity(self, manifest):
        """Verify CHASE 14 subjects have both eyes mapped to the exact same split."""
        chase_entries = [e for e in manifest if e["dataset"] == "CHASE"]
        assert len(chase_entries) == 28

        patient_entries = defaultdict(list)
        for e in chase_entries:
            patient_entries[e["patient_id"]].append(e)

        # Must have exactly 14 unique patients
        assert len(patient_entries) == 14, f"Expected 14 patients, got {len(patient_entries)}"

        # Each patient must have exactly 2 images
        for pid, entries in patient_entries.items():
            assert len(entries) == 2, f"Patient {pid} does not have 2 images"
            splits = {e["split"] for e in entries}
            assert len(splits) == 1, f"Patient {pid} images split across: {splits}"

        # 8 patients in train (16 imgs), 2 patients in val (4 imgs), 4 patients in test (8 imgs)
        split_dist = Counter(entries[0]["split"] for entries in patient_entries.values())
        assert split_dist["train"] == 8
        assert split_dist["val"] == 2
        assert split_dist["test"] == 4

    def test_fives_official_split_preserved(self, manifest):
        """Verify FIVES preserves the official 600 train / 200 test partition."""
        fives = [e for e in manifest if e["dataset"] == "FIVES"]
        assert len(fives) == 800

        split_counts = Counter(e["split"] for e in fives)
        assert split_counts["test"] == 200, f"FIVES test set must be exactly 200, got {split_counts['test']}"
        assert split_counts["train"] == 480
        assert split_counts["val"] == 120
        assert split_counts["train"] + split_counts["val"] == 600

        # Verify test set has 50 per category (A, D, G, N)
        test_cats = Counter(e["category"] for e in fives if e["split"] == "test")
        assert test_cats["FIVES_A"] == 50
        assert test_cats["FIVES_D"] == 50
        assert test_cats["FIVES_G"] == 50
        assert test_cats["FIVES_N"] == 50

    def test_hrf_stratification(self, manifest):
        """Verify HRF category balance across train, val, and test splits."""
        hrf = [e for e in manifest if e["dataset"] == "HRF"]
        assert len(hrf) == 45

        split_counts = Counter(e["split"] for e in hrf)
        assert split_counts["train"] == 30
        assert split_counts["val"] == 6
        assert split_counts["test"] == 9

        # Each split should contain all 3 categories (dr, g, h)
        for sp in ["train", "val", "test"]:
            cats = {e["category"] for e in hrf if e["split"] == sp}
            assert cats == {"HRF_dr", "HRF_g", "HRF_h"}

    def test_stare_held_out_external_benchmark(self, manifest):
        """Verify STARE is 100% held-out test data (never seen during training)."""
        stare = [e for e in manifest if e["dataset"] == "STARE"]
        assert len(stare) == 20
        for e in stare:
            assert e["split"] == "test"
            assert e["is_external_test"] is True

    def test_duplicate_drive_exclusion(self, manifest):
        """Verify archive1 DRIVE duplicates are completely excluded from manifest."""
        archive_drive_entries = [
            e for e in manifest if "archive1\\DRIVE" in e["image_path"] or "archive1/DRIVE" in e["image_path"]
        ]
        assert len(archive_drive_entries) == 0, "Duplicate archive1 DRIVE entries must not be present"
