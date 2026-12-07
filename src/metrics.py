import numpy as np


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Computes Receiver Operating Characteristic Area Under Curve (ROC-AUC)
    using pure NumPy trapezoidal integration over sorted ranks.
    WDAC and AppLocker safe without external C/DLL dependencies.
    """
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=np.float32)
    n_pos = int(y_true.sum())
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    desc = np.argsort(-y_score, kind="mergesort")
    y_s = y_true[desc]
    tps = np.cumsum(y_s)
    fps = np.cumsum(~y_s)
    tpr = np.r_[0, tps / n_pos]
    fpr = np.r_[0, fps / n_neg]
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))


def pixel_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray, fov_mask: np.ndarray, prob_mask: np.ndarray | None = None) -> dict:
    """
    pred_mask: (H, W) uint8 binary prediction
    gt_mask:   (H, W) bool ground truth
    fov_mask:  (H, W) bool
    prob_mask: (H, W) float, optional - required for AUC

    Returns: dice, sensitivity, specificity, accuracy, auc (if prob_mask given)
    All metrics computed inside the FOV only.
    """
    valid_pred = pred_mask[fov_mask].astype(bool)
    valid_gt = gt_mask[fov_mask].astype(bool)

    tp = np.logical_and(valid_pred, valid_gt).sum()
    tn = np.logical_and(~valid_pred, ~valid_gt).sum()
    fp = np.logical_and(valid_pred, ~valid_gt).sum()
    fn = np.logical_and(~valid_pred, valid_gt).sum()

    eps = 1e-8
    
    sensitivity = tp / (tp + fn + eps)
    specificity = tn / (tn + fp + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    
    # Dice = 2 * TP / (2*TP + FP + FN)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)

    precision = tp / (tp + fp + eps)
    iou = tp / (tp + fp + fn + eps)
    
    metrics = {
        "dice": float(dice),
        "iou": float(iou),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "accuracy": float(accuracy),
        "precision": float(precision),
    }

    if prob_mask is not None:
        valid_prob = prob_mask[fov_mask]
        try:
            auc = compute_roc_auc(valid_gt, valid_prob)
        except Exception:
            auc = 0.5  # Fallback if only one class is present
        metrics["auc"] = float(auc)

    return metrics
