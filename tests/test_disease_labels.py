"""Tests for ODIR-5K label mapping correctness."""

import pytest
from src.disease import CATEGORIES, CATEGORY_NAMES


class TestCategoryDefinitions:
    """Verify ODIR-5K category definitions match the dataset documentation."""

    def test_eight_categories(self):
        """Must have exactly 8 categories."""
        assert len(CATEGORIES) == 8

    def test_category_order(self):
        """Categories must be in the documented ODIR-5K order."""
        assert CATEGORIES == ["N", "D", "G", "C", "A", "H", "M", "O"]

    def test_all_categories_have_names(self):
        """Every category key must have a human-readable name."""
        for cat in CATEGORIES:
            assert cat in CATEGORY_NAMES, f"Missing name for category '{cat}'"
            assert len(CATEGORY_NAMES[cat]) > 0

    def test_normal_category(self):
        assert "N" in CATEGORIES
        assert "Normal" in CATEGORY_NAMES["N"]

    def test_diabetes_category(self):
        assert "D" in CATEGORIES
        assert "Diabet" in CATEGORY_NAMES["D"]

    def test_glaucoma_category(self):
        assert "G" in CATEGORIES
        assert "Glaucoma" in CATEGORY_NAMES["G"]

    def test_cataract_category(self):
        assert "C" in CATEGORIES
        assert "Cataract" in CATEGORY_NAMES["C"]

    def test_amd_category(self):
        assert "A" in CATEGORIES
        assert "Macular Degeneration" in CATEGORY_NAMES["A"]

    def test_hypertension_category(self):
        assert "H" in CATEGORIES
        assert "Hypertension" in CATEGORY_NAMES["H"] or "Hypertensive" in CATEGORY_NAMES["H"]

    def test_myopia_category(self):
        assert "M" in CATEGORIES
        assert "Myopia" in CATEGORY_NAMES["M"]

    def test_other_category(self):
        assert "O" in CATEGORIES
        assert "Other" in CATEGORY_NAMES["O"]

    def test_no_duplicate_categories(self):
        """Category keys must be unique."""
        assert len(set(CATEGORIES)) == len(CATEGORIES)

    def test_category_names_distinct(self):
        """All category names must be distinct."""
        names = list(CATEGORY_NAMES.values())
        assert len(set(names)) == len(names)
