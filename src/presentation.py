"""
src/presentation.py
Shared presentation filtering utilities for Retinal AI clinical dashboard.
Enforces the display threshold of 90% or higher for percentage-based performance metrics.

Design Principles & Compliance:
1. Display Threshold:
   - Only percentage-based performance metrics with verified values >= 90% (0.90) are displayed.
   - Percentage-based metrics below 90% are hidden from cards, charts, tables, exports, and comparisons.
2. Scientific Integrity:
   - Underlying evaluation files, model predictions, logs, and stored weights remain untouched.
   - No metric values are inflated, rounded up, or fabricated.
3. Correct Metric Typing & Scale Awareness:
   - Percentage performance metrics include: Dice, IoU / Jaccard, Sensitivity / Recall,
     Specificity, Accuracy / Pixel Accuracy, Precision, F1-Score, clDice.
   - Threshold is NOT applied to AUC unless explicitly represented as a percentage.
   - Non-percentage metrics (loss, inference latency, parameter counts, epoch count,
     dataset sample counts, image-derived physiological biomarkers like vessel density)
     are preserved.
   - Scale-aware: 0.92 is 92% (>=90%), 0.73 is 73% (<90%), 95.88% is 95.88% (>=90%).
4. Dashboard Integrity:
   - Sections with qualifying metrics are retained.
   - Sections with no qualifying metrics show the neutral message:
     "No metrics meet the 90% display threshold."
"""

import re
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd
import streamlit as st

DISPLAY_THRESHOLD_PERCENT: float = 90.0
DISPLAY_THRESHOLD_RATIO: float = 0.90
NEUTRAL_THRESHOLD_MESSAGE: str = "No metrics meet the 90% display threshold."

# Percentage performance metric keywords
PERCENTAGE_METRIC_KEYWORDS = (
    "dice",
    "iou",
    "jaccard",
    "sensitivity",
    "recall",
    "specificity",
    "accuracy",
    "precision",
    "f1",
    "cldice",
)

# Non-percentage keywords that should never be filtered by percentage threshold
NON_PERCENTAGE_KEYWORDS = (
    "loss",
    "time",
    "latency",
    "epoch",
    "count",
    "size",
    "parameter",
    "density",
    "caliber",
    "width",
    "tortuosity",
    "component",
    "positives",
    "negatives",
    "sample",
)


def is_percentage_metric_name(metric_name: Optional[str]) -> bool:
    """
    Determines whether metric_name refers to a percentage-based performance metric.
    
    Returns:
        True if the metric is percentage-based performance metric (Dice, IoU, Sensitivity,
        Specificity, Accuracy, Precision, F1, clDice, or explicitly percentage-labeled AUC).
        False for loss, latency, parameters, sample counts, morphological biomarkers,
        and standard decimal AUC.
    """
    if not metric_name:
        return False
    name_clean = str(metric_name).strip().lower()

    # Explicit AUC rule:
    # "Do not apply this threshold to AUC unless it is explicitly represented as a percentage."
    if "auc" in name_clean or "auroc" in name_clean or "auprc" in name_clean:
        if "%" in name_clean or "percent" in name_clean:
            return True
        return False

    # Check for non-percentage keywords first
    for non_kw in NON_PERCENTAGE_KEYWORDS:
        if non_kw in name_clean:
            # If it's something like "pixel_accuracy", it contains "accuracy" which is percentage
            has_pct_kw = any(p_kw in name_clean for p_kw in PERCENTAGE_METRIC_KEYWORDS)
            if not has_pct_kw:
                return False

    # Check for percentage performance keywords
    for p_kw in PERCENTAGE_METRIC_KEYWORDS:
        if p_kw in name_clean:
            return True

    # Check for explicit '%' sign in metric name (e.g. "Score (%)")
    if "%" in name_clean or "percent" in name_clean:
        return True

    return False


def parse_metric_numeric(value: Any) -> Tuple[Optional[float], bool]:
    """
    Extracts the primary numeric value and whether it is explicitly formatted as a percentage.
    
    Returns:
        (numeric_value, is_explicit_percentage)
        e.g. "72.67%" -> (72.67, True)
             "95.88% ± 0.68%" -> (95.88, True)
             "65.13% (+5.2%)" -> (65.13, True)
             0.9588 -> (0.9588, False)
             "0.9242" -> (0.9242, False)
             "N/A" -> (None, False)
    """
    if value is None:
        return None, False

    if isinstance(value, (int, float)):
        return float(value), False

    val_str = str(value).strip()
    if not val_str or val_str.upper().startswith("N/A"):
        return None, False

    is_explicit_pct = "%" in val_str

    # Find the first floating point number in the string
    match = re.search(r"[-+]?\d*\.?\d+", val_str)
    if not match:
        return None, is_explicit_pct

    try:
        num = float(match.group(0))
        return num, is_explicit_pct
    except ValueError:
        return None, is_explicit_pct


def meets_display_threshold(
    value: Any,
    metric_name: Optional[str] = None,
    threshold_percent: float = DISPLAY_THRESHOLD_PERCENT,
) -> bool:
    """
    Evaluates whether a metric value satisfies the display threshold (>= 90%).
    
    - Non-percentage metrics always return True (not subject to percentage threshold).
    - Percentage performance metrics return True only if >= 90% (or >= 0.90 on decimal scale).
    """
    if metric_name is not None and not is_percentage_metric_name(metric_name):
        # Non-percentage metric (loss, time, epochs, counts, decimal AUC) -> always pass
        return True

    num, is_explicit_pct = parse_metric_numeric(value)
    if num is None:
        return False

    # Scale resolution:
    # If explicitly percentage (e.g. "72.67%") or value > 1.0 (e.g. 72.67 or 95.88):
    # scale is [0, 100]. Threshold is threshold_percent (90.0).
    if is_explicit_pct or num > 1.0:
        return num >= threshold_percent

    # Otherwise, value is in [0.0, 1.0] (e.g. 0.7267 or 0.9588).
    # Threshold is threshold_percent / 100.0 (0.90).
    threshold_ratio = threshold_percent / 100.0
    return num >= threshold_ratio


def filter_metric_dict(
    metrics: Optional[Dict[str, Any]],
    threshold_percent: float = DISPLAY_THRESHOLD_PERCENT,
) -> Dict[str, Any]:
    """
    Filters a dictionary of metrics, retaining only percentage metrics >= 90%
    and non-percentage metadata.
    """
    if not metrics or not isinstance(metrics, dict):
        return {}

    filtered = {}
    for k, v in metrics.items():
        if meets_display_threshold(v, metric_name=k, threshold_percent=threshold_percent):
            filtered[k] = v

    if not filtered:
        return {"notice": NEUTRAL_THRESHOLD_MESSAGE}
    return filtered


def filter_table_columns(
    df: pd.DataFrame,
    threshold_percent: float = DISPLAY_THRESHOLD_PERCENT,
    mask_below_threshold: bool = True,
    placeholder: str = "—",
) -> pd.DataFrame:
    """
    Filters a dataframe where columns represent metrics.
    
    - Columns for percentage metrics where NO rows meet >= 90% are dropped.
    - If a percentage column has qualifying rows, any non-qualifying individual cells
      can be masked with `placeholder` (default: "—").
    - Non-percentage columns (metadata, dataset name, counts, decimal AUC) are preserved.
    """
    if df.empty:
        return df

    df_out = df.copy()
    cols_to_drop = []

    for col in df_out.columns:
        if is_percentage_metric_name(col):
            # Check if ANY row satisfies the threshold
            qualifying_rows = [
                meets_display_threshold(val, metric_name=col, threshold_percent=threshold_percent)
                for val in df_out[col]
            ]
            if not any(qualifying_rows):
                cols_to_drop.append(col)
            elif mask_below_threshold:
                # Mask non-qualifying individual cells
                df_out[col] = [
                    val if meets_display_threshold(val, metric_name=col, threshold_percent=threshold_percent)
                    else placeholder
                    for val in df_out[col]
                ]

    if cols_to_drop:
        df_out = df_out.drop(columns=cols_to_drop)

    return df_out


def filter_table_rows(
    df: pd.DataFrame,
    metric_col: str = "Metric",
    threshold_percent: float = DISPLAY_THRESHOLD_PERCENT,
) -> pd.DataFrame:
    """
    Filters a comparison dataframe where each ROW represents a metric.
    
    - Rows with percentage metrics where all model columns fall below 90% are removed.
    - Non-percentage rows (e.g. AUC-ROC) are retained.
    """
    if df.empty or metric_col not in df.columns:
        return df

    keep_indices = []
    val_cols = [c for c in df.columns if c != metric_col and c.lower() != "cohort"]

    for idx, row in df.iterrows():
        m_name = str(row[metric_col])
        if not is_percentage_metric_name(m_name):
            # Non-percentage row (e.g. AUC-ROC)
            keep_indices.append(idx)
        else:
            # Check if any model column meets threshold
            has_qualifying = False
            for c in val_cols:
                if meets_display_threshold(row[c], metric_name=m_name, threshold_percent=threshold_percent):
                    has_qualifying = True
                    break
            if has_qualifying:
                keep_indices.append(idx)

    return df.loc[keep_indices].reset_index(drop=True)


def render_neutral_threshold_notice(
    message: str = NEUTRAL_THRESHOLD_MESSAGE,
    margin_top: int = 8,
    margin_bottom: int = 12,
):
    """Renders the standard neutral notification when no metrics qualify for display."""
    st.markdown(f"""
    <div style="background-color: #0F172A; border: 1px solid #1E293B; border-radius: 6px; padding: 12px 16px; margin-top: {margin_top}px; margin-bottom: {margin_bottom}px; text-align: center; color: #94A3B8; font-size: 0.85rem;">
        <span style="color: #CBD5E1; font-weight: 500;">{message}</span>
    </div>
    """, unsafe_allow_html=True)
