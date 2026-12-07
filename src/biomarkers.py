"""
Microvascular Vessel Structural Measurements & Morphology Extraction

Provides image-derived vascular measurements from binary vessel segmentations:
- Vessel Density (VD)
- Vessel Length Density (VLD)
- Average Vessel Width / Caliber
- Branch-Point (Bifurcation) Count
- End-Point (Terminal Tip) Count
- Segment Tortuosity (Arc-Chord Ratio)
- Connectivity & Fragmentation Indices

IMPORTANT CLINICAL RESEARCH NOTICE:
These values represent technical image-derived measurements and morphological indices,
NOT validated clinical biomarkers, unless correlated with calibrated reference standards.
"""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize
from skimage.measure import label, regionprops


def compute_vessel_biomarkers(
    binary_mask: np.ndarray,
    fov_mask: Optional[np.ndarray] = None,
    pixel_spacing_um: Optional[float] = None
) -> Dict[str, Any]:
    """
    Computes image-derived microvascular morphological measurements.

    Args:
        binary_mask: (H, W) boolean or uint8 binary segmentation where 1=vessel, 0=background.
        fov_mask: (H, W) boolean mask of illuminated retinal aperture. If None, whole frame is used.
        pixel_spacing_um: Optional physical pixel resolution in micrometers/pixel (if calibrated).

    Returns:
        Dictionary of image-derived measurements with units and methodological notes.
    """
    bin_mask = (binary_mask > 0)
    if fov_mask is not None:
        fov = (fov_mask > 0)
        vessel_fov = bin_mask & fov
        fov_area_px = int(fov.sum())
    else:
        vessel_fov = bin_mask
        fov_area_px = int(bin_mask.size)

    total_vessel_pixels = int(vessel_fov.sum())

    if fov_area_px == 0 or total_vessel_pixels == 0:
        return {
            "vessel_density_percent": 0.0,
            "vessel_length_density_percent": 0.0,
            "average_vessel_width_px": 0.0,
            "area_to_length_caliber_px": 0.0,
            "branch_points_count": 0,
            "endpoints_count": 0,
            "median_tortuosity": 1.0,
            "mean_tortuosity": 1.0,
            "connected_components_count": 0,
            "largest_component_ratio_percent": 0.0,
            "fragmentation_index": 0.0,
            "skeleton_pixels": 0,
            "fov_pixels": fov_area_px,
            "vessel_pixels": 0,
            "evaluated_segments_count": 0,
            "is_empty": True
        }

    # 1. Vessel Density (Area Fraction)
    vessel_density = (total_vessel_pixels / fov_area_px) * 100.0

    # 2. Skeletonization (Centerlines)
    skeleton = skeletonize(vessel_fov)
    skeleton_pixels = int(skeleton.sum())
    vessel_length_density = (skeleton_pixels / fov_area_px) * 100.0 if fov_area_px > 0 else 0.0

    # 3. Average Vessel Width (Distance Transform & Area-to-Length ratio)
    dist_map = ndimage.distance_transform_edt(vessel_fov)
    if skeleton_pixels > 0:
        # Radius at skeleton pixels -> Diameter = 2 * radius
        skeleton_widths = 2.0 * dist_map[skeleton]
        avg_vessel_width = float(np.mean(skeleton_widths))
        area_to_length_caliber = float(total_vessel_pixels / skeleton_pixels)
    else:
        avg_vessel_width = 0.0
        area_to_length_caliber = 0.0

    # 4. Topological Branch Points & Endpoints
    # 8-connectivity neighbor count on skeleton
    kernel_8 = np.array([
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1]
    ], dtype=np.uint8)

    neighbor_count = ndimage.convolve(skeleton.astype(np.uint8), kernel_8, mode="constant")
    neighbor_count = neighbor_count * skeleton.astype(np.uint8)

    # Endpoints: Exactly 1 neighbor
    endpoint_mask = (neighbor_count == 1)
    endpoints_count = int(endpoint_mask.sum())

    # Branch points: 3 or more neighbors
    branch_mask = (neighbor_count >= 3)
    # Cluster contiguous branch point pixels to avoid overcounting multi-pixel junction clusters
    labeled_branches, n_branch_clusters = label(branch_mask, connectivity=2, return_num=True)
    branch_points_count = int(n_branch_clusters)

    # 5. Segment Tortuosity (Arc-Chord Ratio on Skeleton Segments)
    # Remove branch points from skeleton to isolate individual vessel branches
    segments_mask = skeleton & (~branch_mask)
    labeled_segments, n_segments = label(segments_mask, connectivity=2, return_num=True)

    tortuosity_list: List[float] = []
    if n_segments > 0:
        props = regionprops(labeled_segments)
        for prop in props:
            coords = prop.coords
            arc_length = len(coords)
            if arc_length >= 8:  # Filter out tiny noise segments (<8 px)
                # Find farthest two points or endpoints of segment
                p0 = coords[0]
                p1 = coords[-1]
                chord_dist = float(np.linalg.norm(p0 - p1))
                if chord_dist > 1.0:
                    tau = float(arc_length / chord_dist)
                    if 1.0 <= tau <= 10.0:  # Physically plausible range
                        tortuosity_list.append(tau)

    if len(tortuosity_list) > 0:
        median_tortuosity = float(np.median(tortuosity_list))
        mean_tortuosity = float(np.mean(tortuosity_list))
    else:
        median_tortuosity = 1.0
        mean_tortuosity = 1.0

    # 6. Connectivity & Fragmentation
    labeled_vessels, n_components = label(vessel_fov, connectivity=2, return_num=True)
    if n_components > 0:
        component_sizes = np.bincount(labeled_vessels.ravel())[1:]
        largest_cc = int(component_sizes.max()) if len(component_sizes) > 0 else 0
        largest_component_ratio = (largest_cc / total_vessel_pixels) * 100.0 if total_vessel_pixels > 0 else 0.0
        # Fragmentation index: disconnected segments per 1000 vessel pixels
        fragmentation_index = float((n_components / max(total_vessel_pixels, 1)) * 1000.0)
    else:
        largest_component_ratio = 0.0
        fragmentation_index = 0.0

    return {
        "vessel_density_percent": round(vessel_density, 2),
        "vessel_length_density_percent": round(vessel_length_density, 2),
        "average_vessel_width_px": round(avg_vessel_width, 2),
        "area_to_length_caliber_px": round(area_to_length_caliber, 2),
        "branch_points_count": branch_points_count,
        "endpoints_count": endpoints_count,
        "median_tortuosity": round(median_tortuosity, 3),
        "mean_tortuosity": round(mean_tortuosity, 3),
        "connected_components_count": n_components,
        "largest_component_ratio_percent": round(largest_component_ratio, 2),
        "fragmentation_index": round(fragmentation_index, 2),
        "skeleton_pixels": skeleton_pixels,
        "fov_pixels": fov_area_px,
        "vessel_pixels": total_vessel_pixels,
        "evaluated_segments_count": len(tortuosity_list),
        "is_empty": False
    }
