import json
from pathlib import Path
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
ODIR_ROOT = Path(r"D:\aiml\archive\ODIR-5K\ODIR-5K")
OUT_DIR = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan"

def verify_odir5k():
    print("Verifying ODIR-5K dataset inventory against disk...")
    excel_path = ODIR_ROOT / "data.xlsx"
    train_dir = ODIR_ROOT / "Training Images"
    test_dir = ODIR_ROOT / "Testing Images"

    df = pd.read_excel(excel_path)
    n_records = len(df)
    print(f"Loaded {n_records} patient records from {excel_path}")

    # Verify train images
    missing_left = []
    missing_right = []
    patient_records = []

    for idx, row in df.iterrows():
        pid = row["ID"]
        left_name = row["Left-Fundus"]
        right_name = row["Right-Fundus"]

        left_path = train_dir / left_name
        right_path = train_dir / right_name

        if not left_path.exists():
            missing_left.append(str(left_path))
        if not right_path.exists():
            missing_right.append(str(right_path))

        patient_records.append({
            "patient_id": pid,
            "age": row["Patient Age"],
            "sex": row["Patient Sex"],
            "left_image": str(left_path),
            "right_image": str(right_path),
            "N": int(row["N"]),
            "D": int(row["D"]),
            "G": int(row["G"]),
            "C": int(row["C"]),
            "A": int(row["A"]),
            "H": int(row["H"]),
            "M": int(row["M"]),
            "O": int(row["O"]),
            "has_ground_truth": True
        })

    print(f"Missing left images: {len(missing_left)}")
    print(f"Missing right images: {len(missing_right)}")

    train_files_on_disk = list(train_dir.glob("*.jpg"))
    print(f"Actual training image files on disk: {len(train_files_on_disk)}")

    test_files_on_disk = list(test_dir.glob("*.jpg"))
    print(f"Actual competition testing image files on disk: {len(test_files_on_disk)}")

    # Check a sample image dimension
    sample_img = Image.open(train_files_on_disk[0])
    print(f"Sample train image size: {sample_img.size}, mode: {sample_img.mode}")

    # Save verified patient manifest
    odir_df = pd.DataFrame(patient_records)
    csv_path = OUT_DIR / "odir5k_patient_manifest.csv"
    odir_df.to_csv(csv_path, index=False)
    print(f"Saved ODIR-5K patient manifest ({len(odir_df)} patients) to {csv_path}")

    return {
        "labeled_patients": n_records,
        "training_images_on_disk": len(train_files_on_disk),
        "missing_images": len(missing_left) + len(missing_right),
        "competition_test_images": len(test_files_on_disk)
    }

if __name__ == "__main__":
    verify_odir5k()
