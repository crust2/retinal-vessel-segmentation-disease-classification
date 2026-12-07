import json
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(r"D:\aiml\retinal_vessel_segmentation")
OUT_DIR = PROJECT_ROOT / "outputs" / "segmentation_multidataset"
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "multidataset"

def run_audit():
    print("======================================================================")
    print("1. CACHE & DATASET SPLIT COUNTS")
    print("======================================================================")
    train_files = sorted(list((CACHE_DIR / "train").glob("*.pt")))
    val_files = sorted(list((CACHE_DIR / "val").glob("*.pt")))
    test_files = sorted(list((CACHE_DIR / "test").glob("*.pt")))

    print(f"Total Cached Graphs: Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}")

    def get_cohort_meta(files):
        counts = {}
        samples = []
        for f in files:
            d = torch.load(f, weights_only=False)
            ds = d["dataset"]
            counts[ds] = counts.get(ds, 0) + 1
            samples.append({
                "dataset": ds,
                "file": f.name,
                "stem": f.stem,
                "has_gt": d.get("has_gt", False),
                "nodes": d["n_nodes"],
                "fov_sum": int(d["fov_mask"].sum()),
                "gt_sum": int(d["gt_mask"].sum()) if d.get("gt_mask") is not None else 0
            })
        return counts, samples

    train_counts, train_samples = get_cohort_meta(train_files)
    val_counts, val_samples = get_cohort_meta(val_files)
    test_counts, test_samples = get_cohort_meta(test_files)

    print("Train counts by dataset:", train_counts)
    print("Val counts by dataset:  ", val_counts)
    print("Test counts by dataset: ", test_counts)

    print("\n======================================================================")
    print("2. PATIENT / IMAGE DISJOINTNESS & ISOLATION CHECKS")
    print("======================================================================")
    train_stems = set(s["stem"] for s in train_samples)
    val_stems = set(s["stem"] for s in val_samples)
    test_stems = set(s["stem"] for s in test_samples)

    train_val_overlap = train_stems.intersection(val_stems)
    train_test_overlap = train_stems.intersection(test_stems)
    val_test_overlap = val_stems.intersection(test_stems)

    print(f"Train/Val stem overlap:  {len(train_val_overlap)} ({train_val_overlap})")
    print(f"Train/Test stem overlap: {len(train_test_overlap)} ({train_test_overlap})")
    print(f"Val/Test stem overlap:   {len(val_test_overlap)} ({val_test_overlap})")

    # CHASE eye pairs check
    # CHASE naming typically Image_01L.jpg, Image_01R.jpg or similar
    chase_train = [s["stem"] for s in train_samples if s["dataset"] == "CHASE"]
    chase_val = [s["stem"] for s in val_samples if s["dataset"] == "CHASE"]
    chase_test = [s["stem"] for s in test_samples if s["dataset"] == "CHASE"]
    print(f"\nCHASE Train ({len(chase_train)}): {chase_train}")
    print(f"CHASE Val   ({len(chase_val)}): {chase_val}")
    print(f"CHASE Test  ({len(chase_test)}): {chase_test}")

    # Check manifest.json
    manifest_path = PROJECT_ROOT / "outputs" / "dataset_audit" / "integration_plan" / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        manifest_len = len(manifest) if isinstance(manifest, list) else len(manifest.get("images", []))
        print(f"\nManifest loaded successfully with {manifest_len} images.")
    else:
        print("Manifest not found at", manifest_path)

    print("\n======================================================================")
    print("3. TRAINING LOG & CHECKPOINT COMPARISON")
    print("======================================================================")
    log_path = OUT_DIR / "training_log.json"
    with open(log_path) as f:
        tlog = json.load(f)

    epochs = tlog["epoch"]
    val_dice = tlog["val_dice"]
    val_loss = tlog["val_loss"]
    best_dice = max(val_dice)
    best_ep = epochs[val_dice.index(best_dice)]
    print(f"Total Epochs in Log: {len(epochs)}")
    print(f"Best Val Dice in Log: {best_dice} at Epoch {best_ep}")
    print(f"Final (Epoch 20) Metrics in Log:")
    print(f"  Train Loss:   {tlog['train_loss'][-1]}")
    print(f"  Val Loss:     {tlog['val_loss'][-1]}")
    print(f"  Val Dice:     {tlog['val_dice'][-1]}")
    print(f"  Val Sens:     {tlog['val_sensitivity'][-1]}")
    print(f"  Val Spec:     {tlog['val_specificity'][-1]}")
    print(f"  Val Acc:      {tlog['val_accuracy'][-1]}")
    print(f"  Per Dataset:  {tlog['per_dataset'][-1]}")

    print("\n======================================================================")
    print("4. INDEPENDENT RECOMPUTATION OF EVAL_VAL")
    print("======================================================================")
    val_csv_path = OUT_DIR / "eval_val" / "per_image_metrics.csv"
    val_summary_path = OUT_DIR / "eval_val" / "summary.json"
    with open(val_summary_path) as f:
        val_summary_file = json.load(f)

    val_csv_rows = []
    with open(val_csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            val_csv_rows.append(r)
    print(f"Val CSV row count: {len(val_csv_rows)}")

    # Recompute metrics from CSV
    val_by_ds = {}
    for r in val_csv_rows:
        ds = r["dataset"]
        val_by_ds.setdefault(ds, []).append({
            "dice": float(r["dice"]),
            "sensitivity": float(r["sensitivity"]),
            "specificity": float(r["specificity"]),
            "accuracy": float(r["accuracy"]),
            "precision": float(r["precision"]),
            "auc": float(r["auc"]) if r["auc"] != "" and r["auc"] is not None else None
        })

    print("Recomputed Val Metrics per Dataset (from per_image_metrics.csv):")
    for ds, items in sorted(val_by_ds.items()):
        d_mean = np.mean([x["dice"] for x in items])
        s_mean = np.mean([x["sensitivity"] for x in items])
        sp_mean = np.mean([x["specificity"] for x in items])
        auc_vals = [x["auc"] for x in items if x["auc"] is not None]
        auc_mean = np.mean(auc_vals) if auc_vals else None
        print(f"  {ds:<8} (N={len(items)}): Dice={d_mean:.4f}, Sens={s_mean:.4f}, Spec={sp_mean:.4f}, AUC={auc_mean:.4f}")

    all_val_dice = [float(r["dice"]) for r in val_csv_rows]
    all_val_sens = [float(r["sensitivity"]) for r in val_csv_rows]
    all_val_spec = [float(r["specificity"]) for r in val_csv_rows]
    all_val_acc = [float(r["accuracy"]) for r in val_csv_rows]
    all_val_auc = [float(r["auc"]) for r in val_csv_rows if r["auc"] != ""]

    print(f"Val Macro Across Images (N={len(all_val_dice)}):")
    print(f"  Dice: {np.mean(all_val_dice):.4f}")
    print(f"  Sens: {np.mean(all_val_sens):.4f}")
    print(f"  Spec: {np.mean(all_val_spec):.4f}")
    print(f"  Acc:  {np.mean(all_val_acc):.4f}")
    print(f"  AUC:  {np.mean(all_val_auc):.4f}")
    print(f"Summary.json MACRO_OVERALL: {val_summary_file.get('MACRO_OVERALL')}")

    print("\n======================================================================")
    print("5. INDEPENDENT RECOMPUTATION OF EVAL_TEST")
    print("======================================================================")
    test_csv_path = OUT_DIR / "eval_test" / "per_image_metrics.csv"
    test_summary_path = OUT_DIR / "eval_test" / "summary.json"
    with open(test_summary_path) as f:
        test_summary_file = json.load(f)

    test_csv_rows = []
    with open(test_csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            test_csv_rows.append(r)
    print(f"Test CSV total row count: {len(test_csv_rows)}")

    annotated_test_rows = [r for r in test_csv_rows if r["dice"] != "" and r["dice"] is not None]
    unannotated_test_rows = [r for r in test_csv_rows if r["dice"] == "" or r["dice"] is None]
    print(f"Annotated test count: {len(annotated_test_rows)}")
    print(f"Unannotated test count: {len(unannotated_test_rows)}")
    print(f"Unannotated datasets: {set(r['dataset'] for r in unannotated_test_rows)}")

    test_by_ds = {}
    for r in annotated_test_rows:
        ds = r["dataset"]
        test_by_ds.setdefault(ds, []).append({
            "dice": float(r["dice"]),
            "sensitivity": float(r["sensitivity"]),
            "specificity": float(r["specificity"]),
            "accuracy": float(r["accuracy"]),
            "precision": float(r["precision"]),
            "auc": float(r["auc"]) if r["auc"] != "" and r["auc"] is not None else None
        })

    print("\nPer-Dataset Test Metrics from CSV:")
    dataset_means = {}
    for ds, items in sorted(test_by_ds.items()):
        d_mean = float(np.mean([x["dice"] for x in items]))
        s_mean = float(np.mean([x["sensitivity"] for x in items]))
        sp_mean = float(np.mean([x["specificity"] for x in items]))
        acc_mean = float(np.mean([x["accuracy"] for x in items]))
        auc_vals = [x["auc"] for x in items if x["auc"] is not None]
        auc_mean = float(np.mean(auc_vals)) if auc_vals else None
        dataset_means[ds] = {
            "count": len(items),
            "dice": d_mean,
            "sens": s_mean,
            "spec": sp_mean,
            "acc": acc_mean,
            "auc": auc_mean
        }
        print(f"  {ds:<8} (N={len(items):02d}): Dice={d_mean:.4f}, Sens={s_mean:.4f}, Spec={sp_mean:.4f}, Acc={acc_mean:.4f}, AUC={auc_mean:.4f}")

    # Aggregation Method 1: Macro-average across all 57 individual annotated test images
    macro_img_dice = float(np.mean([float(r["dice"]) for r in annotated_test_rows]))
    macro_img_sens = float(np.mean([float(r["sensitivity"]) for r in annotated_test_rows]))
    macro_img_spec = float(np.mean([float(r["specificity"]) for r in annotated_test_rows]))
    macro_img_acc = float(np.mean([float(r["accuracy"]) for r in annotated_test_rows]))
    test_aucs = [float(r["auc"]) for r in annotated_test_rows if r["auc"] != ""]
    macro_img_auc = float(np.mean(test_aucs)) if test_aucs else None

    # Aggregation Method 2: Mean of dataset means (Macro across 4 cohorts)
    macro_ds_dice = float(np.mean([v["dice"] for v in dataset_means.values()]))
    macro_ds_sens = float(np.mean([v["sens"] for v in dataset_means.values()]))
    macro_ds_spec = float(np.mean([v["spec"] for v in dataset_means.values()]))
    macro_ds_acc = float(np.mean([v["acc"] for v in dataset_means.values()]))
    macro_ds_auc = float(np.mean([v["auc"] for v in dataset_means.values()]))

    print(f"\nAGGREGATION COMPARISON:")
    print(f"Method 1: Unweighted Image-Level Macro (N={len(annotated_test_rows)} images):")
    print(f"  Dice:        {macro_img_dice:.4f}")
    print(f"  Sensitivity: {macro_img_sens:.4f}")
    print(f"  Specificity: {macro_img_spec:.4f}")
    print(f"  Accuracy:    {macro_img_acc:.4f}")
    print(f"  ROC-AUC:     {macro_img_auc:.4f}")

    print(f"Method 2: Cohort-Level Macro (Mean of the 4 dataset means):")
    print(f"  Dice:        {macro_ds_dice:.4f}")
    print(f"  Sensitivity: {macro_ds_sens:.4f}")
    print(f"  Specificity: {macro_ds_spec:.4f}")
    print(f"  Accuracy:    {macro_ds_acc:.4f}")
    print(f"  ROC-AUC:     {macro_ds_auc:.4f}")

    print("\nSummary.json in eval_test:")
    print(json.dumps(test_summary_file, indent=2))

    print("\n======================================================================")
    print("6. THRESHOLD SWEEP AUDIT (VAL vs TEST)")
    print("======================================================================")
    val_th_path = OUT_DIR / "eval_val" / "threshold_sweep.json"
    test_th_path = OUT_DIR / "eval_test" / "threshold_sweep.json"
    with open(val_th_path) as f:
        val_th = json.load(f)
    with open(test_th_path) as f:
        test_th = json.load(f)

    print("Val Threshold Sweep:")
    for v in val_th:
        print(f"  Th={v['threshold']:.2f}: Dice={v['mean_dice']:.4f}, Sens={v['mean_sensitivity']:.4f}, Spec={v['mean_specificity']:.4f}")
    print("\nTest Threshold Sweep (Diagnostic Only):")
    for t in test_th:
        print(f"  Th={t['threshold']:.2f}: Dice={t['mean_dice']:.4f}, Sens={t['mean_sensitivity']:.4f}, Spec={t['mean_specificity']:.4f}")

    print("\n======================================================================")
    print("7. CHECKPOINT SHA-256 RE-VERIFICATION")
    print("======================================================================")
    ckpts = {
        "checkpoints/best.pt": "264ab2c58e0a2562c8413c7d4e5504334cdb92a98a8c6eecb9bf06a576ed01c9",
        "checkpoints/disease/best.pt": "49eafde3c9605aab905ef98d5fa31bbf7e90a8925ac46752a137c4e56879f9f2",
        "checkpoints/segmentation_pilot/best.pt": "317eae53ede3ed570500b0b037f5f7331903d20428ea700b6ce15664608a05fb",
        "checkpoints/segmentation_pilot/last.pt": "3c26131b0d96e56153f02335efbe7705e3573f068b58ec544750bd9f370897eb",
        "checkpoints/segmentation_multidataset/best.pt": None,
        "checkpoints/segmentation_multidataset/last.pt": None,
    }
    for p_str, expected_hash in ckpts.items():
        p = PROJECT_ROOT / p_str
        if p.exists():
            actual_h = hashlib.sha256(p.read_bytes()).hexdigest()
            status = "MATCH" if expected_hash == actual_h else ("N/A (New)" if expected_hash is None else "MISMATCH")
            print(f"{p_str:<45} : {actual_h} [{status}]")
        else:
            print(f"{p_str:<45} : FILE NOT FOUND")

if __name__ == "__main__":
    run_audit()
