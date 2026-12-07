import torch
import torch.nn.functional as F


def node_loss(
    logits: torch.Tensor,
    y_node: torch.Tensor,
    lambda_bce: float = 0.5,
    lambda_dice: float = 0.5,
    smooth: float = 1.0,
    max_pos_weight: float = 20.0,
) -> torch.Tensor:
    """
    logits: (N,) raw model output (NOT probabilities)
    y_node: (N,) 0.0 / 1.0
    """
    n_pos = y_node.sum()
    n_neg = y_node.numel() - n_pos

    # Weighted BCE, computed on logits for numerical stability.
    if n_pos > 0:
        pos_weight = torch.clamp(n_neg / n_pos, max=max_pos_weight)
    else:
        pos_weight = torch.ones((), device=logits.device)
    
    # We must ensure pos_weight matches y_node dimensions or broadcast correctly.
    # PyTorch BCEWithLogitsLoss expects pos_weight of shape (C,), in our case scalar is fine or tensor of shape (1,)
    bce = F.binary_cross_entropy_with_logits(logits, y_node, pos_weight=pos_weight)

    # Soft Dice on probabilities.
    p = torch.sigmoid(logits)
    intersection = (p * y_node).sum()
    dice_coef = (2 * intersection + smooth) / (p.sum() + y_node.sum() + smooth)

    return lambda_bce * bce + lambda_dice * (1 - dice_coef)
