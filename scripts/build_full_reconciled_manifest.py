import os
import json
from pathlib import Path
from PIL import Image
import pandas as pd

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
ARCHIVE1 = Path(r"D:\aiml\archive1")
OUT_DIR = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def get_img_dims(p: Path):
    try:
        with Image.open(p) as im:
            return f"{im.width}x{im.height}"
    except Exception:
        return "unknown"

def build_manifest():
    print("Building full reconciled image-level manifest across all 5 vessel datasets...")
    records = []

    # 1. DRIVE (40 images: 20 train with masks, 20 test unannotated)
    # DRIVE train
    drive_train_img = ARCHIVE1 / "DRIVE" / "training" / "images"
    drive_train_mask = ARCHIVE1 / "DRIVE" / "training" / "1st_manual"
    drive_train_fov = ARCHIVE1 / "DRIVE" / "training" / "mask"

    # From prior validated split: 16 train, 4 val (patients 21-36 train, 37-40 val)
    train_ids = {f"{i:02d}_training.tif" for i in range(21, 37)}
    val_ids = {f"{i:02d}_training.tif" for i in range(37, 41)}

    for img_file in sorted(drive_train_img.glob("*.tif")):
        pid = img_file.stem.split("_")[0]
        mask_file = drive_train_mask / f"{pid}_manual1.gif"
        fov_file = drive_train_fov / f"{pid}_training_mask.gif"
        split = "train" if img_file.name in train_ids else "val"
        records.append({
            "dataset": "DRIVE",
            "image_id": f"DRIVE_{img_file.stem}",
            "image_path": str(img_file),
            "mask_path": str(mask_file) if mask_file.exists() else None,
            "fov_path": str(fov_file) if fov_file.exists() else None,
            "patient_id": f"DRIVE_P{pid}",
            "subject_group": "training",
            "official_partition": "training",
            "split": split,
            "is_duplicate": False,
            "duplicate_of": None,
            "dimensions": get_img_dims(img_file),
            "has_vessel_mask": True,
            "has_fov_mask": fov_file.exists(),
            "eligible_for_training": True,
            "exclusion_reason": None
        })

    # DRIVE test (20 unannotated test images)
    drive_test_img = ARCHIVE1 / "DRIVE" / "test" / "images"
    drive_test_fov = ARCHIVE1 / "DRIVE" / "test" / "mask"
    for img_file in sorted(drive_test_img.glob("*.tif")):
        pid = img_file.stem.split("_")[0]
        fov_file = drive_test_fov / f"{pid}_test_mask.gif"
        records.append({
            "dataset": "DRIVE",
            "image_id": f"DRIVE_{img_file.stem}",
            "image_path": str(img_file),
            "mask_path": None,
            "fov_path": str(fov_file) if fov_file.exists() else None,
            "patient_id": f"DRIVE_test_P{pid}",
            "subject_group": "test",
            "official_partition": "test",
            "split": "test",
            "is_duplicate": False,
            "duplicate_of": None,
            "dimensions": get_img_dims(img_file),
            "has_vessel_mask": False,
            "has_fov_mask": fov_file.exists(),
            "eligible_for_training": False,
            "exclusion_reason": "Unannotated official test set (no ground-truth vessel masks in consortium setup)"
        })

    # 2. CHASE_DB1 (28 images: 14 patients, eye1 and eye2)
    chase_img = ARCHIVE1 / "CHASE" / "images"
    chase_mask = ARCHIVE1 / "CHASE" / "masks"
    for img_file in sorted(chase_img.glob("*.tif")):
        # e.g., training_01_test.tif, test_01_test.tif
        stem = img_file.stem
        # Map patient pairs: Image_01L/R or training_01/02
        # In this dataset: training_01_test to training_20_test (patients 1-10)
        # test_01_test to test_08_test (patients 11-14)
        if stem.startswith("training_"):
            idx = int(stem.split("_")[1])
            pat_num = (idx - 1) // 2 + 1
            eye = 1 if (idx % 2 == 1) else 2
            split = "train" if pat_num <= 8 else "val" # P1-P8 train (16 img), P9-P10 val (4 img)
            pid = f"CHASE_P{pat_num:02d}"
            part = "training"
        else:
            idx = int(stem.split("_")[1])
            pat_num = 10 + (idx - 1) // 2 + 1
            eye = 1 if (idx % 2 == 1) else 2
            split = "test" # P11-P14 test (8 img)
            pid = f"CHASE_P{pat_num:02d}"
            part = "test"

        mask_candidate = chase_mask / f"{stem.replace('_test', '_manual1')}.tif"
        if not mask_candidate.exists():
            mask_candidate = chase_mask / f"{stem}_1stHO.png"

        records.append({
            "dataset": "CHASE",
            "image_id": f"CHASE_{stem}",
            "image_path": str(img_file),
            "mask_path": str(mask_candidate) if mask_candidate.exists() else None,
            "fov_path": None,
            "patient_id": pid,
            "subject_group": f"p{pat_num:02d}_eye{eye}",
            "official_partition": part,
            "split": split,
            "is_duplicate": False,
            "duplicate_of": None,
            "dimensions": get_img_dims(img_file),
            "has_vessel_mask": mask_candidate.exists(),
            "has_fov_mask": False,
            "eligible_for_training": split in ["train", "val"],
            "exclusion_reason": None if split in ["train", "val"] else "Patient-preserved held-out test cohort"
        })

    # 3. FIVES (800 images: 600 official train -> 480 train / 120 val; 200 official test)
    fives_img = ARCHIVE1 / "FIVES" / "images"
    fives_mask = ARCHIVE1 / "FIVES" / "masks"
    
    # Stratified split: 600 official train (train_1_A to train_600_N)
    # Load previous split from dataset_manifest.csv if available for 100% reproducibility
    prev_manifest_path = OUT_DIR / "dataset_manifest.csv"
    prev_splits = {}
    if prev_manifest_path.exists():
        prev_df = pd.read_csv(prev_manifest_path)
        for _, row in prev_df.iterrows():
            if row["dataset"] == "FIVES":
                fname = Path(row["image_path"]).name
                prev_splits[fname] = row["split"]

    for img_file in sorted(fives_img.glob("*.png")):
        stem = img_file.stem
        is_test = stem.startswith("test_")
        mask_file = fives_mask / f"{stem}.png"
        
        if is_test:
            split = "test"
            part = "official_test"
            eligible = False
            excl = "Official held-out test partition"
        else:
            part = "official_train"
            eligible = True
            excl = None
            split = prev_splits.get(img_file.name, "train")

        records.append({
            "dataset": "FIVES",
            "image_id": f"FIVES_{stem}",
            "image_path": str(img_file),
            "mask_path": str(mask_file) if mask_file.exists() else None,
            "fov_path": None,
            "patient_id": f"FIVES_{stem}",
            "subject_group": stem.split("_")[-1] if "_" in stem else "unknown",
            "official_partition": part,
            "split": split,
            "is_duplicate": False,
            "duplicate_of": None,
            "dimensions": get_img_dims(img_file),
            "has_vessel_mask": mask_file.exists(),
            "has_fov_mask": False,
            "eligible_for_training": eligible,
            "exclusion_reason": excl
        })

    # 4. HRF (45 images: 30 train, 6 val, 9 test)
    hrf_img = ARCHIVE1 / "HRF" / "images"
    hrf_mask = ARCHIVE1 / "HRF" / "masks"
    hrf_fov = ARCHIVE1 / "HRF" / "roi_masks"

    prev_hrf_splits = {}
    if prev_manifest_path.exists():
        for _, row in prev_df.iterrows():
            if row["dataset"] == "HRF":
                fname = Path(row["image_path"]).name
                prev_hrf_splits[fname] = row["split"]

    for img_file in sorted(hrf_img.glob("*.*")):
        stem = img_file.stem
        mask_file = hrf_mask / f"{stem}.tif"
        fov_file = hrf_fov / f"{stem}_mask.tif"
        split = prev_hrf_splits.get(img_file.name, "train")
        records.append({
            "dataset": "HRF",
            "image_id": f"HRF_{stem}",
            "image_path": str(img_file),
            "mask_path": str(mask_file) if mask_file.exists() else None,
            "fov_path": str(fov_file) if fov_file.exists() else None,
            "patient_id": f"HRF_{stem}",
            "subject_group": stem.split("_")[-1].lower() if "_" in stem else "unknown",
            "official_partition": "full_cohort",
            "split": split,
            "is_duplicate": False,
            "duplicate_of": None,
            "dimensions": get_img_dims(img_file),
            "has_vessel_mask": mask_file.exists(),
            "has_fov_mask": fov_file.exists(),
            "eligible_for_training": split in ["train", "val"],
            "exclusion_reason": None if split in ["train", "val"] else "Documented held-out test partition"
        })

    # 5. STARE (40 files: 20 unique .ppm, 20 duplicate .ppm.png)
    stare_img = ARCHIVE1 / "STARE" / "images"
    stare_mask = ARCHIVE1 / "STARE" / "masks"

    for img_file in sorted(stare_img.glob("*.*")):
        name = img_file.name
        is_dup = name.endswith(".ppm.png")
        if is_dup:
            base_name = name.replace(".ppm.png", ".ppm")
            base_stem = name.replace(".ppm.png", "")
            mask_file = stare_mask / f"{base_stem}.ah.ppm.png"
            records.append({
                "dataset": "STARE",
                "image_id": f"STARE_{name}",
                "image_path": str(img_file),
                "mask_path": str(mask_file) if mask_file.exists() else None,
                "fov_path": None,
                "patient_id": f"STARE_{base_stem}",
                "subject_group": "external_benchmark_duplicate",
                "official_partition": "external_benchmark",
                "split": "test",
                "is_duplicate": True,
                "duplicate_of": f"STARE_{base_stem}",
                "dimensions": get_img_dims(img_file),
                "has_vessel_mask": mask_file.exists(),
                "has_fov_mask": False,
                "eligible_for_training": False,
                "exclusion_reason": "Duplicate format (PNG export of PPM original)"
            })
        else:
            stem = img_file.stem
            mask_file = stare_mask / f"{stem}.ah.ppm"
            records.append({
                "dataset": "STARE",
                "image_id": f"STARE_{stem}",
                "image_path": str(img_file),
                "mask_path": str(mask_file) if mask_file.exists() else None,
                "fov_path": None,
                "patient_id": f"STARE_{stem}",
                "subject_group": "external_benchmark",
                "official_partition": "external_benchmark",
                "split": "test",
                "is_duplicate": False,
                "duplicate_of": None,
                "dimensions": get_img_dims(img_file),
                "has_vessel_mask": mask_file.exists(),
                "has_fov_mask": False,
                "eligible_for_training": False,
                "exclusion_reason": "Dedicated held-out external evaluation benchmark"
            })

    df = pd.DataFrame(records)
    print(f"\nManifest built successfully!")
    print(f"Total rows in manifest: {len(df)}")
    print(f"  Unique images (is_duplicate==False): {len(df[~df['is_duplicate']])}")
    print(f"  Duplicate images (is_duplicate==True): {len(df[df['is_duplicate']])}")
    print(f"\nSplit distribution across unique images:")
    unique_df = df[~df['is_duplicate']]
    print(unique_df.groupby(['dataset', 'split']).size())
    print(f"\nEligibility for supervised training across unique images:")
    print(unique_df['eligible_for_training'].value_counts())

    # Save to CSV and JSON
    csv_out = OUT_DIR / "full_dataset_manifest.csv"
    json_out = OUT_DIR / "full_dataset_manifest.json"
    df.to_csv(csv_out, index=False)
    with open(json_out, "w") as f:
        json.dump(records, f, indent=2)
    print(f"Saved manifest to: {csv_out} and {json_out}")

if __name__ == "__main__":
    build_manifest()
