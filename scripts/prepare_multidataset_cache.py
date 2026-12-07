"""
Pre-caching pipeline for full multi-dataset retinal vessel segmentation.
Processes raw images and masks from DRIVE, CHASE, HRF, FIVES, and STARE into
PyG graph data structures (.pt files) under data/cache/multidataset/.

Features:
- Idempotent: checks for existing valid cache files and skips them.
- Reuses existing pilot and DRIVE cache files without recomputing.
- Multi-process parallel execution for fast, memory-safe throughput.
- Full traceability: logs timings, node counts, edge counts, and cache size.
"""
import os
import sys
import glob
import time
import json
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import preprocess_fundus_image, compute_fov_mask
from src.graph_construction import generate_superpixels, extract_node_features, build_candidate_edges
from src.utils import derive_node_labels

CACHE_BASE = PROJECT_ROOT / "data" / "cache" / "multidataset"
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan" / "manifest.json"


def load_raw_image(path: str) -> np.ndarray:
    img = np.array(Image.open(path))
    if img.ndim == 2:
        return np.stack([img] * 3, axis=-1)
    elif img.shape[2] >= 3:
        return img[:, :, :3]
    return img


def load_raw_mask(path: Optional[str]) -> Optional[np.ndarray]:
    if not path or not os.path.exists(path):
        return None
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[:, :, 0]
    return (m > 127).astype(np.uint8)


def load_raw_fov(path: Optional[str]) -> Optional[np.ndarray]:
    if not path or not os.path.exists(path):
        return None
    f = np.array(Image.open(path))
    if f.ndim == 3:
        f = f[:, :, 0]
    return (f > 127).astype(bool)


def process_single_entry(entry: dict, out_path: str, patch_size: int = 1024, n_patch_seg: int = 4000) -> dict:
    """
    Worker function executed in parallel for a single manifest entry.
    """
    t0 = time.time()
    ds = entry["dataset"]
    img_path = entry["image_path"]
    mask_path = entry.get("mask_path")
    fov_path = entry.get("fov_path")
    stem = Path(img_path).stem
    out_file = Path(out_path)

    img = load_raw_image(img_path)
    mask = load_raw_mask(mask_path)
    fov = load_raw_fov(fov_path)

    # 1. Preprocessing
    proc, comp_fov = preprocess_fundus_image(
        img, fov,
        clahe_clip_limit=2.0,
        clahe_tile_grid_size=(8, 8),
        apply_denoise=False
    )
    H, W = proc.shape

    # 2. Graph construction
    if ds in ["FIVES", "HRF"]:
        # Tiled / Patch-based processing: central 1024x1024 patch
        y0, x0 = (H - patch_size) // 2, (W - patch_size) // 2
        p_proc = proc[y0:y0+patch_size, x0:x0+patch_size]
        p_fov = comp_fov[y0:y0+patch_size, x0:x0+patch_size]
        p_mask = mask[y0:y0+patch_size, x0:x0+patch_size] if mask is not None else None
        p_img = img[y0:y0+patch_size, x0:x0+patch_size]

        label_map, n_nodes = generate_superpixels(p_proc, p_fov, n_segments=n_patch_seg, compactness=0.05)
        x, pos = extract_node_features(p_proc, label_map, n_nodes, p_fov, use_frangi=True, frangi_sigmas=(1, 2, 3))
        edge_index = build_candidate_edges(label_map, n_nodes)

        if p_mask is not None:
            y_node = derive_node_labels(label_map, p_mask.astype(bool), n_nodes, threshold=0.5)
            has_gt = True
        else:
            y_node = np.zeros(n_nodes, dtype=np.float32)
            has_gt = False

        cached_data = {
            "x": torch.from_numpy(x).float(),
            "edge_index": torch.from_numpy(edge_index).long(),
            "pos": torch.from_numpy(pos).float(),
            "y_node": torch.from_numpy(y_node).float(),
            "label_map": label_map,
            "fov_mask": p_fov,
            "gt_mask": p_mask,
            "has_gt": has_gt,
            "n_nodes": n_nodes,
            "image_path": img_path,
            "original_image": p_img,
            "bbox": (y0, x0, y0+patch_size, x0+patch_size),
            "parent_shape": (H, W),
            "dataset": ds,
        }
    else:
        # Full-frame processing (DRIVE: 8000 nodes, CHASE: 8000 nodes, STARE: 4500 nodes)
        n_seg = 4500 if ds == "STARE" else 8000
        label_map, n_nodes = generate_superpixels(proc, comp_fov, n_segments=n_seg, compactness=0.05)
        x, pos = extract_node_features(proc, label_map, n_nodes, comp_fov, use_frangi=True, frangi_sigmas=(1, 2, 3))
        edge_index = build_candidate_edges(label_map, n_nodes)

        if mask is not None:
            y_node = derive_node_labels(label_map, mask.astype(bool), n_nodes, threshold=0.5)
            has_gt = True
        else:
            y_node = np.zeros(n_nodes, dtype=np.float32)
            has_gt = False

        cached_data = {
            "x": torch.from_numpy(x).float(),
            "edge_index": torch.from_numpy(edge_index).long(),
            "pos": torch.from_numpy(pos).float(),
            "y_node": torch.from_numpy(y_node).float(),
            "label_map": label_map,
            "fov_mask": comp_fov,
            "gt_mask": mask,
            "has_gt": has_gt,
            "n_nodes": n_nodes,
            "image_path": img_path,
            "original_image": img,
            "bbox": (0, 0, H, W),
            "parent_shape": (H, W),
            "dataset": ds,
        }

    # Save atomically
    tmp_out = out_file.with_suffix(".tmp.pt")
    torch.save(cached_data, tmp_out)
    shutil.move(str(tmp_out), str(out_file))

    elapsed = time.time() - t0
    return {
        "dataset": ds,
        "sample": stem,
        "nodes": n_nodes,
        "edges": edge_index.shape[1],
        "time_sec": round(elapsed, 2),
        "status": "cached",
        "path": str(out_file)
    }


def prepare_cache(
    fives_train_limit: int = 48,
    fives_val_limit: int = 16,
    fives_test_limit: int = 20,
    max_workers: int = 10
):
    print("=" * 80)
    print("STARTING MULTI-DATASET GRAPH CACHING PIPELINE")
    print(f"Destination: {CACHE_BASE}")
    print(f"FIVES limits: train={fives_train_limit}, val={fives_val_limit}, test={fives_test_limit}")
    print("=" * 80)

    for split in ["train", "val", "test"]:
        (CACHE_BASE / split).mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    # 1. Select entries for each split
    # DRIVE: 16 train, 4 val, 20 test
    # CHASE: 16 train, 4 val, 8 test
    # HRF: 30 train, 6 val, 9 test
    # STARE: 20 test
    # FIVES: stratified selection across categories (A, D, G, N)

    selected_entries = []

    for split in ["train", "val", "test"]:
        entries_split = [e for e in manifest if e["split"] == split]

        # Non-FIVES: take all
        for e in entries_split:
            if e["dataset"] != "FIVES":
                selected_entries.append((split, e))

        # FIVES: stratified selection
        fives_entries = [e for e in entries_split if e["dataset"] == "FIVES"]
        limit = fives_train_limit if split == "train" else (fives_val_limit if split == "val" else fives_test_limit)

        if limit > 0 and limit < len(fives_entries):
            # Stratify evenly across categories A, D, G, N
            by_cat = {}
            for e in fives_entries:
                by_cat.setdefault(e["category"], []).append(e)

            per_cat = max(1, limit // len(by_cat))
            chosen = []
            for cat, items in sorted(by_cat.items()):
                # Prioritize any already in pilot cache
                in_pilot = [x for x in items if f"FIVES_{Path(x['image_path']).stem}.pt" in os.listdir("data/cache/pilot/" + ("train" if split=="train" else "val"))] if split != "test" else []
                remaining = [x for x in items if x not in in_pilot]
                cat_chosen = in_pilot + remaining[:max(0, per_cat - len(in_pilot))]
                chosen.extend(cat_chosen[:per_cat])
            for e in chosen:
                selected_entries.append((split, e))
        else:
            for e in fives_entries:
                selected_entries.append((split, e))

    print(f"\nTotal selected cohort: {len(selected_entries)} entries across train/val/test")
    counts = {}
    for split, e in selected_entries:
        counts[(e["dataset"], split)] = counts.get((e["dataset"], split), 0) + 1
    for k, v in sorted(counts.items()):
        print(f"  {k[0]:<6} [{k[1]:<5}]: {v} images")

    # 2. Check existing cache & reuse
    tasks = []
    reused_count = 0

    pilot_train_files = {Path(p).name: p for p in glob.glob("data/cache/pilot/train/*.pt")}
    pilot_val_files = {Path(p).name: p for p in glob.glob("data/cache/pilot/val/*.pt")}
    drive_train_files = {Path(p).name: p for p in glob.glob("data/cache/DRIVE/train/*.pt")}
    drive_val_files = {Path(p).name: p for p in glob.glob("data/cache/DRIVE/val/*.pt")}

    for split, entry in selected_entries:
        ds = entry["dataset"]
        stem = Path(entry["image_path"]).stem
        cache_name = f"{ds}_{stem}.pt"
        out_path = CACHE_BASE / split / cache_name

        # Check if already present and valid in multidataset cache
        if validate_cached_graph(out_path):
            reused_count += 1
            continue

        # Check if in pilot cache
        if split == "train" and cache_name in pilot_train_files:
            shutil.copy2(pilot_train_files[cache_name], out_path)
            reused_count += 1
            continue
        elif split == "val" and cache_name in pilot_val_files:
            shutil.copy2(pilot_val_files[cache_name], out_path)
            reused_count += 1
            continue

        # Check if in DRIVE cache
        drive_name = f"{stem}.pt"
        if ds == "DRIVE" and split == "train" and drive_name in drive_train_files:
            d = torch.load(drive_train_files[drive_name], weights_only=False)
            d["dataset"] = "DRIVE"
            d["parent_shape"] = (584, 565)
            torch.save(d, out_path)
            reused_count += 1
            continue
        elif ds == "DRIVE" and split == "val" and drive_name in drive_val_files:
            d = torch.load(drive_val_files[drive_name], weights_only=False)
            d["dataset"] = "DRIVE"
            d["parent_shape"] = (584, 565)
            torch.save(d, out_path)
            reused_count += 1
            continue

        # Otherwise queue for parallel processing
        tasks.append((entry, str(out_path)))

    print(f"\nAlready cached / reused: {reused_count} files")
    print(f"Remaining to process: {len(tasks)} files using {max_workers} parallel workers")

    # 3. Parallel execution for missing samples
    t_start = time.time()
    results = []

    if tasks:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {
                executor.submit(process_single_entry, entry, out_path): (entry, out_path)
                for entry, out_path in tasks
            }
            completed = 0
            for future in as_completed(future_to_task):
                entry, out_path = future_to_task[future]
                try:
                    res = future.result()
                    results.append(res)
                    completed += 1
                    print(f"[{completed:02d}/{len(tasks):02d}] Cached {res['dataset']:<5} {res['sample']} ({res['nodes']} nodes, {res['edges']} edges) in {res['time_sec']}s")
                except Exception as e:
                    print(f"[ERROR] Failed caching {entry['dataset']} {entry['image_path']}: {e}")
                    raise e

    total_time = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"CACHING PIPELINE COMPLETE in {total_time:.2f}s!")
    print(f"Total cached files in {CACHE_BASE}:")
    for s in ["train", "val", "test"]:
        cached_s = list((CACHE_BASE / s).glob("*.pt"))
        print(f"  {s}: {len(cached_s)} files")
    print("=" * 80)

    # Save cache summary
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_cohort": len(selected_entries),
        "reused_count": reused_count,
        "processed_count": len(tasks),
        "processing_time_sec": round(total_time, 2),
        "splits": {
            s: len(list((CACHE_BASE / s).glob("*.pt"))) for s in ["train", "val", "test"]
        }
    }
    out_meta = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan" / "next_stage" / "cache_summary.json"
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    with open(out_meta, "w") as f:
        json.dump(summary, f, indent=2)


def validate_cached_graph(file_path: Path) -> bool:
    try:
        if not file_path.exists() or file_path.stat().st_size < 1000:
            return False
        d = torch.load(file_path, weights_only=False)
        required_keys = {"x", "edge_index", "pos", "y_node", "label_map", "fov_mask"}
        if not required_keys.issubset(set(d.keys())):
            return False
        if d["x"].shape[0] < 10 or d["edge_index"].ndim != 2:
            return False
        if not torch.isfinite(d["x"]).all() or not torch.isfinite(d["pos"]).all():
            return False
        return True
    except Exception:
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fives-train-limit", type=int, default=480)
    parser.add_argument("--fives-val-limit", type=int, default=120)
    parser.add_argument("--fives-test-limit", type=int, default=200)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    prepare_cache(
        fives_train_limit=args.fives_train_limit,
        fives_val_limit=args.fives_val_limit,
        fives_test_limit=args.fives_test_limit,
        max_workers=args.workers
    )
