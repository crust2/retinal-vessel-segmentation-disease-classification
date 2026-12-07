from typing import Optional, Any
import warnings
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import mark_boundaries
from skimage.color import label2rgb


def safe_image_for_display(
    img: Any,
    mask: Optional[np.ndarray] = None,
    name: str = "Image",
    as_uint8: Optional[bool] = None
) -> Optional[np.ndarray]:
    """
    Safely sanitizes, converts, and normalizes an image/array for display (e.g. st.image).
    
    Guarantees:
      - Floating-point RGB or grayscale images are finite and strictly within [0.0, 1.0].
      - uint8 images are preserved in [0, 255] without destructive re-normalization.
      - Boolean masks are scaled to {0, 255} uint8.
      - Integer label maps (superpixel IDs) are converted to a proper RGB visualization
        rather than treating arbitrary label IDs as image intensities.
      - Non-finite values (NaN / Inf) are sanitized cleanly with fallback.
      - Existing valid RGB colours and contrast are preserved.
    """
    if img is None:
        return None

    arr = np.asarray(img)

    # 1. Sanitize non-finite values (NaN, +Inf, -Inf)
    if not np.all(np.isfinite(arr)):
        warnings.warn(f"Non-finite values detected in {name}; sanitizing to finite bounds.")
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)

    # 2. Boolean masks -> uint8 {0, 255}
    if arr.dtype == bool or np.issubdtype(arr.dtype, np.bool_):
        return (arr.astype(np.uint8) * 255)

    # 3. Integer arrays
    if np.issubdtype(arr.dtype, np.integer):
        # 3A. Binary mask encoded as integers {0, 1}
        uvals = np.unique(arr)
        if len(uvals) <= 2 and set(uvals).issubset({0, 1}):
            return (arr.astype(np.uint8) * 255)
        elif len(uvals) <= 2 and set(uvals).issubset({0, 255}):
            return arr.astype(np.uint8)
        
        # 3B. Multi-label map / superpixel-ID array (2D array with IDs > 1)
        if arr.ndim == 2 and arr.max() > 1:
            rgb = label2rgb(arr, bg_label=-1)
            if as_uint8 is True:
                return (np.clip(rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
            return rgb.astype(np.float32)
        
        # 3C. Valid uint8 image (RGB or grayscale) -> preserve exactly
        if arr.dtype == np.uint8:
            return arr
        
        # 3D. Other integer types in [0, 255]
        if arr.min() >= 0 and arr.max() <= 255:
            return arr.astype(np.uint8)

    # 4. Floating-point arrays
    if np.issubdtype(arr.dtype, np.floating):
        amin = float(arr.min())
        amax = float(arr.max())

        # 4A. Floating point image already in [0.0, 1.0] (with numerical tolerance)
        if amin >= -1e-5 and amax <= 1.0 + 1e-5:
            arr_clipped = np.clip(arr, 0.0, 1.0)
            if as_uint8 is True:
                return (arr_clipped * 255.0).round().astype(np.uint8)
            return arr_clipped.astype(np.float32)

        # 4B. Float representation of byte intensities [0.0, 255.0]
        if amin >= 0.0 and amax <= 255.0 and amax > 1.0:
            if as_uint8 is True:
                return np.clip(arr, 0.0, 255.0).round().astype(np.uint8)
            return (np.clip(arr, 0.0, 255.0) / 255.0).astype(np.float32)

        # 4C. Standardized / arbitrary range floating point (e.g. min < 0 or max > 255)
        if mask is not None and np.any(mask):
            m_vals = arr[mask]
            m_min = float(m_vals.min())
            m_max = float(m_vals.max())
            out = np.zeros_like(arr, dtype=np.float32)
            if m_max > m_min:
                out[mask] = (arr[mask] - m_min) / (m_max - m_min)
            else:
                out[mask] = 0.5
        else:
            if amax > amin:
                out = (arr - amin) / (amax - amin)
            else:
                out = np.zeros_like(arr, dtype=np.float32)

        out = np.clip(out, 0.0, 1.0)
        if as_uint8 is True:
            return (out * 255.0).round().astype(np.uint8)
        return out.astype(np.float32)

    return arr


def render_slic_boundaries(
    background_image: np.ndarray,
    label_map: np.ndarray,
    fov_mask: Optional[np.ndarray] = None,
    color: tuple[float, float, float] = (1.0, 1.0, 0.0),
    mode: str = "thin"
) -> np.ndarray:
    """
    Renders SLIC superpixel boundaries onto a background image safely.
    Handles standardized or raw floating point inputs by safely normalizing
    the background before boundary marking, guaranteeing finite values in [0.0, 1.0].
    """
    bg = safe_image_for_display(background_image, mask=fov_mask, name="SLIC Background", as_uint8=False)
    if bg is None:
        raise ValueError("Background image for SLIC boundaries cannot be None")
    
    bound = mark_boundaries(bg, label_map, color=color, mode=mode)
    return np.clip(bound, 0.0, 1.0).astype(np.float32)


def visualize_results(image, green, fov, label_map, gt, prob_mask, pred_mask, save_path):
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.flatten()
    
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    
    axes[1].imshow(green, cmap="gray")
    axes[1].set_title("Green Channel")
    
    axes[2].imshow(fov, cmap="gray")
    axes[2].set_title("FOV Mask")
    
    # Show superpixel boundaries using label_map
    img_bound = mark_boundaries(image, label_map, color=(1, 0, 0))
    axes[3].imshow(img_bound)
    axes[3].set_title("Superpixel Boundaries")
    
    if gt is not None:
        axes[4].imshow(gt, cmap="gray")
        axes[4].set_title("Ground Truth")
    else:
        axes[4].imshow(np.zeros_like(green), cmap="gray")
        axes[4].set_title("Ground Truth (Not Available)")
        
    axes[5].imshow(prob_mask, cmap="jet")
    axes[5].set_title("Predicted Probability")
    
    axes[6].imshow(pred_mask, cmap="gray")
    axes[6].set_title("Predicted Binary")
    
    if gt is not None:
        error = np.zeros((*gt.shape, 3), dtype=np.float32)
        error[np.logical_and(pred_mask, ~gt)] = [1, 0, 0] # False Positive (Red)
        error[np.logical_and(~pred_mask, gt)] = [0, 0, 1] # False Negative (Blue)
        error[np.logical_and(pred_mask, gt)] = [0, 1, 0] # True Positive (Green)
        error[~fov] = 0
        axes[7].imshow(error)
        axes[7].set_title("Error Map (G:TP, R:FP, B:FN, K:TN)")
    else:
        axes[7].imshow(np.zeros((*green.shape, 3), dtype=np.float32))
        axes[7].set_title("Error Map (Not Available)")
        
    # Prediction overlay
    pred_overlay = mark_boundaries(image, pred_mask, color=(0, 1, 0), mode='thick')
    axes[8].imshow(pred_overlay)
    axes[8].set_title("Prediction Overlay")
        
    for ax in axes:
        ax.axis('off')
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


if __name__ == "__main__":
    from pathlib import Path
    import torch
    from src.models.hybrid_model import HybridVesselSegmentationModel
    from src.reconstruction import reconstruct_mask, binarize

    project_root = Path(__file__).resolve().parent.parent
    cache_sample = project_root / "data" / "cache" / "DRIVE" / "val" / "37_training.pt"
    ckpt_path = project_root / "checkpoints" / "best.pt"
    out_dir = project_root / "outputs" / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_vis = out_dir / "demo_visualization.png"

    print("Running standalone retinal vessel visualization demo...")
    if cache_sample.exists() and ckpt_path.exists():
        device = torch.device("cpu")
        data = torch.load(cache_sample, map_location=device, weights_only=False)
        image = data["original_image"]
        green = image[:, :, 1] if image.ndim == 3 else image
        fov = data["fov_mask"]
        gt = data["gt_mask"]
        label_map = data["label_map"]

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
            classifier_hidden=32
        ).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()

        with torch.no_grad():
            node_probs = model.predict_proba(data["x"].to(device), data["edge_index"].to(device), data["pos"].to(device)).cpu().numpy()

        prob_mask = reconstruct_mask(node_probs, label_map)
        pred_mask = binarize(prob_mask, threshold=0.50)

        visualize_results(image, green, fov, label_map, gt, prob_mask, pred_mask, str(out_vis))
        print(f"9-Panel visualization successfully generated and saved to: {out_vis}")
    else:
        print(f"Sample data or checkpoint not found. Check {cache_sample} and {ckpt_path}")

