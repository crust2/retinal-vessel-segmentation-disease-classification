"""
tests/test_display_threshold.py
Unit tests verifying the 90% display threshold implementation in src/presentation.py.

Verifies:
1. Metrics >= 90% remain visible.
2. Metrics < 90% are hidden.
3. Scale awareness: 0.92 == 92% (>= 90%), 0.73 == 73% (< 90%).
4. Percentage vs non-percentage metrics distinction (Dice, IoU, Sens, Spec, Acc, Prec, F1 vs Loss, Latency, Params).
5. AUC rule: only filtered if explicitly labeled as percentage.
6. Table column filtering, row filtering, metric dictionary filtering, and neutral fallback message.
"""

import pytest
import pandas as pd
from src.presentation import (
    DISPLAY_THRESHOLD_PERCENT,
    DISPLAY_THRESHOLD_RATIO,
    NEUTRAL_THRESHOLD_MESSAGE,
    is_percentage_metric_name,
    parse_metric_numeric,
    meets_display_threshold,
    filter_metric_dict,
    filter_table_columns,
    filter_table_rows,
)


def test_is_percentage_metric_name():
    # Percentage-based metrics
    assert is_percentage_metric_name("Dice Score")
    assert is_percentage_metric_name("Dice Coefficient")
    assert is_percentage_metric_name("Macro Dice")
    assert is_percentage_metric_name("IoU (Jaccard)")
    assert is_percentage_metric_name("Sensitivity (Recall)")
    assert is_percentage_metric_name("Specificity")
    assert is_percentage_metric_name("Accuracy")
    assert is_percentage_metric_name("Pixel Accuracy")
    assert is_percentage_metric_name("Precision")
    assert is_percentage_metric_name("F1-Score")
    assert is_percentage_metric_name("Macro F1-Score")
    assert is_percentage_metric_name("Micro F1-Score")
    assert is_percentage_metric_name("clDice (Centerline)")
    assert is_percentage_metric_name("Score (%)")

    # AUC: non-percentage unless explicitly formatted with '%'
    assert not is_percentage_metric_name("AUC-ROC")
    assert not is_percentage_metric_name("ROC-AUC")
    assert not is_percentage_metric_name("Macro AUROC")
    assert not is_percentage_metric_name("Macro AUPRC")
    assert not is_percentage_metric_name("auc")
    assert is_percentage_metric_name("AUC (%)")
    assert is_percentage_metric_name("AUROC (Percent)")

    # Non-percentage metrics
    assert not is_percentage_metric_name("Loss")
    assert not is_percentage_metric_name("Training Loss")
    assert not is_percentage_metric_name("Validation Loss")
    assert not is_percentage_metric_name("Inference Time")
    assert not is_percentage_metric_name("Latency")
    assert not is_percentage_metric_name("Epoch")
    assert not is_percentage_metric_name("GNN Parameters")
    assert not is_percentage_metric_name("Positives")
    assert not is_percentage_metric_name("Negatives")
    assert not is_percentage_metric_name("Vessel Density")  # Physiological measurement


def test_parse_metric_numeric():
    # String percentages
    num, is_pct = parse_metric_numeric("72.67%")
    assert num == 72.67 and is_pct

    num, is_pct = parse_metric_numeric("95.88% ± 0.68%")
    assert num == 95.88 and is_pct

    num, is_pct = parse_metric_numeric("65.13% (+5.2%)")
    assert num == 65.13 and is_pct

    # Decimals
    num, is_pct = parse_metric_numeric(0.9242)
    assert num == 0.9242 and not is_pct

    num, is_pct = parse_metric_numeric("0.9242")
    assert num == 0.9242 and not is_pct

    # N/A and invalid
    num, _ = parse_metric_numeric("N/A")
    assert num is None
    num, _ = parse_metric_numeric(None)
    assert num is None


def test_meets_display_threshold_percentage_metrics():
    # Below 90% (must be hidden -> False)
    assert not meets_display_threshold(0.7267, "dice")
    assert not meets_display_threshold("72.67%", "Dice Coefficient")
    assert not meets_display_threshold("57.07%", "IoU (Jaccard)")
    assert not meets_display_threshold("74.10%", "Sensitivity (Recall)")
    assert not meets_display_threshold("71.53%", "Precision")
    assert not meets_display_threshold("75.77%", "clDice")
    assert not meets_display_threshold(0.2545, "Macro F1-Score")
    assert not meets_display_threshold(0.3851, "Macro F1-Score")
    assert not meets_display_threshold("82.42%", "Specificity")  # Normal fundus spec < 90%

    # At or Above 90% (must remain visible -> True)
    assert meets_display_threshold(0.9588, "specificity")
    assert meets_display_threshold("95.88%", "Specificity")
    assert meets_display_threshold("96.40%", "Specificity")
    assert meets_display_threshold("93.21%", "Pixel Accuracy")
    assert meets_display_threshold("94.06%", "Accuracy")
    assert meets_display_threshold(0.9000, "Accuracy")
    assert meets_display_threshold("90.00%", "Sensitivity")
    assert meets_display_threshold("98.02%", "Specificity")
    assert meets_display_threshold("100.00%", "Specificity")


def test_meets_display_threshold_non_percentage_metrics():
    # Non-percentage metrics should NOT be filtered out by percentage threshold
    assert meets_display_threshold(0.2520, "Best Val Loss")
    assert meets_display_threshold("575.9 ms", "Inference Time")
    assert meets_display_threshold(84353, "GNN Parameters")
    assert meets_display_threshold(78, "Epoch")
    assert meets_display_threshold("0.9242", "AUC-ROC")  # Decimal AUC preserved
    assert meets_display_threshold("0.7054", "Macro AUROC")  # Decimal AUC preserved


def test_filter_metric_dict():
    raw_metrics = {
        "dice": 0.7267,
        "iou": 0.5707,
        "sensitivity": 0.7410,
        "specificity": 0.9588,
        "precision": 0.7153,
        "accuracy": 0.9321,
        "cldice": 0.7577,
        "auc": 0.9242,
    }

    filtered = filter_metric_dict(raw_metrics)

    # Values below 90% hidden
    assert "dice" not in filtered
    assert "iou" not in filtered
    assert "sensitivity" not in filtered
    assert "precision" not in filtered
    assert "cldice" not in filtered

    # Values >= 90% preserved
    assert filtered["specificity"] == 0.9588
    assert filtered["accuracy"] == 0.9321
    assert filtered["auc"] == 0.9242


def test_filter_metric_dict_none_qualifying():
    poor_metrics = {
        "dice": 0.60,
        "iou": 0.45,
        "sensitivity": 0.70,
    }
    filtered = filter_metric_dict(poor_metrics)
    assert "notice" in filtered
    assert filtered["notice"] == NEUTRAL_THRESHOLD_MESSAGE


def test_filter_table_columns():
    df = pd.DataFrame([
        {"Dataset": "Cohort A", "Dice (%)": "65.0%", "Specificity (%)": "96.0%", "Accuracy (%)": "92.0%"},
        {"Dataset": "Cohort B", "Dice (%)": "70.0%", "Specificity (%)": "88.0%", "Accuracy (%)": "94.0%"},
    ])

    df_filtered = filter_table_columns(df)

    # Dice (%) has no values >= 90% -> column dropped
    assert "Dice (%)" not in df_filtered.columns

    # Specificity (%) and Accuracy (%) have qualifying values -> retained
    assert "Specificity (%)" in df_filtered.columns
    assert "Accuracy (%)" in df_filtered.columns
    assert "Dataset" in df_filtered.columns

    # Row 0 Specificity is 96.0% (kept)
    assert df_filtered.loc[0, "Specificity (%)"] == "96.0%"
    # Row 1 Specificity is 88.0% (<90%, masked with "—")
    assert df_filtered.loc[1, "Specificity (%)"] == "—"


def test_filter_table_rows():
    df = pd.DataFrame([
        {"Cohort": "Consortium", "Metric": "Dice (%)", "Baseline": "61.91%", "Champion": "65.13%"},
        {"Cohort": "Consortium", "Metric": "Precision (%)", "Baseline": "56.47%", "Champion": "64.01%"},
        {"Cohort": "Consortium", "Metric": "AUC-ROC", "Baseline": "0.9204", "Champion": "0.9302"},
        {"Cohort": "Consortium", "Metric": "Specificity (%)", "Baseline": "94.90%", "Champion": "96.40%"},
    ])

    df_filtered = filter_table_rows(df, metric_col="Metric")

    metrics_remaining = list(df_filtered["Metric"])
    assert "Dice (%)" not in metrics_remaining
    assert "Precision (%)" not in metrics_remaining
    assert "AUC-ROC" in metrics_remaining
    assert "Specificity (%)" in metrics_remaining


def test_apptest_overview_cards_hide_sub90():
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    project_root = Path("d:/aiml/retinal_vessel_segmentation")
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    # Check markdown elements for sub-90% metrics in DRIVE Baseline cohort
    all_markdown = " ".join([m.value for m in at.markdown])

    # Qualifying metrics must be present
    assert "Specificity" in all_markdown
    assert "95.88%" in all_markdown
    assert "Pixel Accuracy" in all_markdown
    assert "93.21%" in all_markdown
    assert "AUC-ROC" in all_markdown
    assert "0.9242" in all_markdown
    assert "Inference Time" in all_markdown

    # Non-qualifying percentage metrics must NOT be present in cards
    assert "72.67%" not in all_markdown
    assert "71.53%" not in all_markdown
    assert "57.07%" not in all_markdown
    assert "74.10%" not in all_markdown
    assert "75.77%" not in all_markdown

    # Now switch to Consortium cohort
    cohort_radio = at.radio[0]
    cohort_radio.set_value("Consortium Multi-Dataset Held-Out Test Cohort (N=237, Champion GVRF tau* = 0.60)").run()
    assert not at.exception

    all_markdown_consortium = " ".join([m.value for m in at.markdown])
    # Qualifying metrics must be present
    assert "96.40%" in all_markdown_consortium
    assert "94.06%" in all_markdown_consortium
    assert "0.9302" in all_markdown_consortium

    # Sub-90% metrics must NOT be present in cards
    assert "65.13%" not in all_markdown_consortium
    assert "64.01%" not in all_markdown_consortium
    assert "49.84%" not in all_markdown_consortium
    assert "68.50%" not in all_markdown_consortium
    assert "64.38%" not in all_markdown_consortium


def test_apptest_pipeline_run_metric_cards_threshold():
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    project_root = Path("d:/aiml/retinal_vessel_segmentation")
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=120)
    at.run()

    # Load DRIVE #21 preset
    at.sidebar.checkbox[0].check().run()
    assert not at.exception

    # Run diagnostic pipeline
    at.sidebar.button[0].click().run()
    assert not at.exception

    # Check metrics rendered via st.metric
    rendered_metrics = {m.label: m.value for m in at.metric}

    # Qualifying performance metrics (>= 90%) must be rendered
    assert "Specificity" in rendered_metrics
    spec_val = float(rendered_metrics["Specificity"].replace("%", ""))
    assert spec_val >= 90.0

    assert "Accuracy" in rendered_metrics
    acc_val = float(rendered_metrics["Accuracy"].replace("%", ""))
    assert acc_val >= 90.0

    # On DRIVE #21, precision is 93.57% (>= 90%) so it qualifies and is rendered
    assert "Precision" in rendered_metrics
    prec_val = float(rendered_metrics["Precision"].replace("%", ""))
    assert prec_val >= 90.0

    # Verify every displayed percentage performance metric is >= 90%
    for label, val_str in rendered_metrics.items():
        if is_percentage_metric_name(label):
            num, _ = parse_metric_numeric(val_str)
            assert num is not None and num >= 90.0, f"{label} value {val_str} is below 90% threshold!"

    # Sub-90% percentage performance metrics MUST NOT be rendered as metric cards
    assert "Dice Score" not in rendered_metrics
    assert "IoU (Jaccard)" not in rendered_metrics
    assert "Sensitivity" not in rendered_metrics
    assert "clDice" not in rendered_metrics
