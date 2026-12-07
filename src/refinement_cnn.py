"""
Residual CNN Refinement Head and Continuous clDice (Centerline Dice) Loss
for Pixel-Level Retinal Microvascular Refinement.

Combines high-frequency optical vessel contrast from the fundus green channel
with coarse superpixel GNN probability maps. Trained using a compound topology-preserving
loss (Soft Dice + Weighted BCE + Continuous clDice).
"""
from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.morphology import skeletonize

from src.refinement import extract_vessel_guide


class ResidualBlock(nn.Module):
    """2-layer residual block with batch normalization and leaky ReLU."""
    def __init__(self, channels: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


class ResidualCNNRefinementHead(nn.Module):
    """
    Lightweight fully-convolutional residual refinement head.
    
    Inputs:
        guide: (B, 1, H, W) optical vessel guide (CLAHE-enhanced inverted green spectrum).
        prob_map: (B, 1, H, W) coarse GNN superpixel probability map.
    Output:
        refined_prob: (B, 1, H, W) refined pixel-level probability map.
        refined_logit: (B, 1, H, W) refined pixel logits.
    """
    def __init__(self, in_channels: int = 2, hidden_channels: int = 16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.res1 = ResidualBlock(hidden_channels)
        self.res2 = ResidualBlock(hidden_channels)
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        
        # Zero-initialization guarantees that at initialization, residual = 0
        # and refined_prob identically matches input GNN probability.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, guide: torch.Tensor, prob_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([guide, prob_map], dim=1)
        feat = self.stem(x)
        feat = self.res1(feat)
        feat = self.res2(feat)
        residual = self.head(feat)

        # Logit-space residual connection
        p_clamped = torch.clamp(prob_map, 1e-6, 1.0 - 1e-6)
        logit_gnn = torch.log(p_clamped / (1.0 - p_clamped))
        refined_logit = logit_gnn + residual
        refined_prob = torch.sigmoid(refined_logit)
        return refined_prob, refined_logit


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    """Soft erosion using min-pooling."""
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    """Soft dilation using max-pooling."""
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def soft_open(img: torch.Tensor) -> torch.Tensor:
    """Soft opening (erosion followed by dilation)."""
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iters: int = 3) -> torch.Tensor:
    """Differentiable continuous soft skeletonization (Shit et al., CVPR 2021)."""
    img_curr = img
    skel = F.relu(img_curr - soft_open(img_curr))
    for _ in range(iters):
        img_curr = soft_erode(img_curr)
        skel = skel + F.relu(img_curr - soft_open(img_curr))
    return torch.clamp(skel, 0.0, 1.0)


def soft_cldice_loss(pred_prob: torch.Tensor, gt_mask: torch.Tensor, iters: int = 3, smooth: float = 1.0) -> torch.Tensor:
    """
    Continuous Centerline Dice (clDice) loss.
    Optimizes topological connectivity of vessel centerlines.
    """
    skel_pred = soft_skeletonize(pred_prob, iters=iters)
    skel_gt = soft_skeletonize(gt_mask, iters=iters)
    tprec = (torch.sum(skel_pred * gt_mask) + smooth) / (torch.sum(skel_pred) + smooth)
    tsens = (torch.sum(pred_prob * skel_gt) + smooth) / (torch.sum(skel_gt) + smooth)
    cldice = 2.0 * tprec * tsens / (tprec + tsens + 1e-8)
    return 1.0 - cldice


def compound_refinement_loss(
    refined_prob: torch.Tensor,
    refined_logit: torch.Tensor,
    gt_mask: torch.Tensor,
    fov_mask: Optional[torch.Tensor] = None,
    lambda_dice: float = 0.4,
    lambda_bce: float = 0.3,
    lambda_cldice: float = 0.3,
    smooth: float = 1.0,
    pos_weight: float = 5.0
) -> torch.Tensor:
    """
    Compound loss for thin vessel refinement:
    L = lambda_dice * L_Dice + lambda_bce * L_BCE + lambda_cldice * L_clDice
    """
    if fov_mask is not None:
        p = refined_prob * fov_mask
        y = gt_mask * fov_mask
        logit = refined_logit
    else:
        p = refined_prob
        y = gt_mask
        logit = refined_logit

    # 1. Soft Dice
    intersection = torch.sum(p * y)
    dice_loss = 1.0 - (2.0 * intersection + smooth) / (torch.sum(p) + torch.sum(y) + smooth)

    # 2. Weighted BCE
    pw = torch.tensor([pos_weight], device=logit.device)
    if fov_mask is not None:
        bce = F.binary_cross_entropy_with_logits(logit[fov_mask > 0], y[fov_mask > 0], pos_weight=pw)
    else:
        bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pw)

    # 3. Continuous clDice
    cldice_loss = soft_cldice_loss(p, y)

    total_loss = lambda_dice * dice_loss + lambda_bce * bce + lambda_cldice * cldice_loss
    return total_loss


def compute_cldice_metric(pred_bin: np.ndarray, gt_mask: np.ndarray, fov_mask: Optional[np.ndarray] = None) -> float:
    """
    Computes exact morphological centerline Dice (clDice) metric on binary masks.
    """
    if fov_mask is not None:
        p = (pred_bin > 0) & (fov_mask > 0)
        y = (gt_mask > 0) & (fov_mask > 0)
    else:
        p = pred_bin > 0
        y = gt_mask > 0

    if p.sum() == 0 and y.sum() == 0:
        return 1.0
    if p.sum() == 0 or y.sum() == 0:
        return 0.0

    sk_p = skeletonize(p)
    sk_y = skeletonize(y)

    t_prec = (sk_p & y).sum() / max(sk_p.sum(), 1)
    t_sens = (sk_y & p).sum() / max(sk_y.sum(), 1)
    
    if (t_prec + t_sens) < 1e-8:
        return 0.0
    return float(2.0 * t_prec * t_sens / (t_prec + t_sens))
