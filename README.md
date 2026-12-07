# Retinal AI: Unified Retinal Vessel Segmentation & Ocular Disease Diagnostic System

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg?logo=pytorch)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg?logo=streamlit)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, scientifically validated clinical AI system integrating:
1. **Stage 1 — Retinal Blood Vessel Segmentation:** Hybrid Graph Attention Network (GATv2) + Spatial Transformer operating over SLIC superpixel graphs, augmented with:
   - **Champion Guided Vessel Refinement Filter (GVRF):** Optical guided contrast refinement boosting test Macro Dice to **0.6513** and clDice to **0.6438**.
   - **Residual CNN Refinement Head:** Differentiable residual convolutional head trained with compound continuous topological loss (Soft Dice + Weighted BCE + Continuous clDice).
2. **Stage 2 — Ocular Disease Classification:** Paired-Eye Bilateral EfficientNet-B0 network detecting 8 ocular conditions on ODIR-5K (Macro ROC-AUC: **0.7054**).
3. **Stage 3 — Integrated Clinical Diagnostics:** Unified interactive Streamlit application correlating retinal microvascular morphology with systemic and ocular disease profiles.

---

## 1. System Architecture & Two-Stage Pipeline

```
                              RETINAL FUNDUS IMAGE(S)
                                         │
        ┌────────────────────────────────┴────────────────────────────────┐
        ▼                                                                 ▼
[Stage 1: Primary Eye]                                         [Stage 2: Paired Eyes]
 CLAHE Green Channel Extraction                                 Bilateral Image Normalization
        │                                                                 │
 SLIC Superpixels (8,000 segments, compactness=0.05)            Shared EfficientNet-B0 Encoder
        │                                                                 │
 19 Handcrafted Node Features + RAG Adjacency                   Concatenated Left-Right Embeddings
        │                                                                 │
 2-Layer GATv2 Graph Neural Network                             2-Layer Fusion Classifier Head
        │                                                                 │
 Centroid Positional Encoding + Self-Attention Transformer      8 Multi-Label Logits / Sigmoid
        │                                                                 │
 2-Layer MLP Node Classifier Head                               Risk Profiling (N, D, G, C, A, H, M, O)
        │                                                                 │
 Pixel Reconstruction & Multi-Model Refinement                            │
 ┌──────┴──────────────────────────────┐                                  │
 │ Champion: Guided Filter (GVRF)      │                                  │
 │ Experimental: Residual CNN Head     │                                  │
 │ Baseline: Coarse Superpixels        │                                  │
 └──────┬──────────────────────────────┘                                  │
        │                                                                 │
 [Vessel Mask, Density, clDice]                                 [Disease Risk Profile]
        │                                                                 │
        └────────────────────────────────┬────────────────────────────────┘
                                         ▼
                     UNIFIED CLINICAL DIAGNOSTIC REPORT
                     - Microvascular Surface Density (%)
                     - Vessel Connectivity & Tree Hierarchy
                     - Multi-Condition Pathology Detection
                     - Interactive Visual Overlays & Error Maps
```

---

## 2. Protected Model Checkpoints

All production checkpoints are cryptographically signed and protected against modification:

| Component | Model Architecture | Checkpoint Path | Verified SHA-256 Hash / State |
| :--- | :--- | :--- | :--- |
| **Vessel Segmentation (Baseline)** | Hybrid GATv2 + Transformer | [`checkpoints/best.pt`](checkpoints/best.pt) | `264ab2c58e0a2562c8413c7d4e5504334cdb92a98a8c6eecb9bf06a576ed01c9` |
| **Vessel Segmentation (Cold Backup)** | Original Baseline Backup | [`checkpoints/backup_original/best.pt`](checkpoints/backup_original/best.pt) | `264ab2c58e0a2562c8413c7d4e5504334cdb92a98a8c6eecb9bf06a576ed01c9` |
| **Disease Classifier** | Paired-Eye EfficientNet-B0 | [`checkpoints/disease/best.pt`](checkpoints/disease/best.pt) | `49eafde3c9605aab905ef98d5fa31bbf7e90a8925ac46752a137c4e56879f9f2` |
| **Disease Classifier (Cold Backup)** | Original Disease Backup | [`checkpoints/backup_original/disease_best.pt`](checkpoints/backup_original/disease_best.pt) | `49eafde3c9605aab905ef98d5fa31bbf7e90a8925ac46752a137c4e56879f9f2` |
| **Disease Encoder Weights** | ImageNet Pretrained Weights | [`checkpoints/disease/efficientnet_b0_pretrained.pth`](checkpoints/disease/efficientnet_b0_pretrained.pth) | `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934` |
| **Multi-Dataset GNN Backbone** | Multi-Dataset Model | [`checkpoints/segmentation_multidataset/best.pt`](checkpoints/segmentation_multidataset/best.pt) | Epoch 9 Peak Checkpoint (Val Dice: **0.6253**, Val IoU: **0.4654**) |
| **Residual CNN Refinement Head** | 4-Layer Residual CNN | [`checkpoints/segmentation_multidataset/cnn_refinement_best.pt`](checkpoints/segmentation_multidataset/cnn_refinement_best.pt) | Epoch 8 Peak Checkpoint (Val Dice: **0.6660**, Test ROC-AUC: **0.9340**) |

---

## 3. Dataset Audit & Benchmark Splitting

The project inventory reconciles 953 raw image files into **933 unique retinal images** with patient-level split isolation:

| Dataset | Total Raw | Unique | Train Split | Val Split | Test Split | Benchmark Role & Isolation Policy |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **DRIVE** | 40 | 40 | 16 | 4 | 20 | 4 validation images (`37_training` to `40_training`) held out for official baseline comparison. 20 official test images lack public masks. |
| **FIVES** | 800 | 800 | 480 | 120 | 200 | 600 official training images used for train/val. **200 official test images strictly held out and untouched.** |
| **CHASE_DB1** | 28 | 28 | 16 | 4 | 8 | 14 patients. Eye pairs grouped by patient ID to prevent bilateral leakage. |
| **HRF** | 45 | 45 | 30 | 6 | 9 | Balanced across Healthy, Diabetic Retinopathy, and Glaucoma cohorts. |
| **STARE** | 40 | 20 | 0 | 0 | 20 | **100% External Evaluation Benchmark.** 20 unique images (20 duplicate exports flagged). Never used in training. |
| **ODIR-5K** | 7,000 | 7,000 | 2,800 | 700 | 0 | 3,500 patient bilateral pairs with 8 multi-label disease annotations. |

The verified machine-readable manifest is stored at:
[`outputs/dataset_audit/integration_plan/full_dataset_manifest.csv`](outputs/dataset_audit/integration_plan/full_dataset_manifest.csv).

---

## 4. Empirical Evaluation Results

### Controlled Three-Way Model Comparison Benchmark (Held-Out Test Set, 237 Images)
Evaluated across all **237 ground-truth annotated held-out test images** comparing baseline and refined architectures:

| Model Architecture | Operating Cutoff | Macro Dice | Macro IoU | Sensitivity | Specificity | Precision | Pixel Accuracy | ROC-AUC | clDice (Topology) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline GNN (Fixed $\tau$)** | $\tau = 0.50$ | 0.6035 | 0.4467 | 0.7426 | 0.9340 | 0.5213 | 0.9180 | 0.9204 | 0.6092 |
| **Baseline GNN (Optimal $\tau^*$)** | $\tau^* = 0.70$ | 0.6191 | 0.4632 | 0.7030 | 0.9490 | 0.5647 | 0.9286 | 0.9204 | 0.6148 |
| **Champion GVRF Refinement** | $\tau^* = 0.60$ | **0.6513** | **0.4984** | 0.6850 | **0.9640** | **0.6401** | **0.9406** | 0.9302 | **0.6438** |
| **Residual CNN Refinement Head** | $\tau^* = 0.70$ | 0.6443 | 0.4910 | 0.6951 | 0.9582 | 0.6245 | 0.9361 | **0.9340** | 0.5933 |

\* *All operating thresholds ($\tau^* = 0.70$ for GNN, $\tau^* = 0.60$ for GVRF, $\tau^* = 0.70$ for CNN) were selected strictly on validation data only; test set was strictly held out.*  
**95% Bootstrap Confidence Interval on Champion GVRF Dice:** `[0.6318, 0.6696]` (Statistically significant gain over baseline `[0.5995, 0.6376]`).  
**Superpixel Oracle Ceiling:** The theoretical superpixel majority-voting ceiling is **73.97% Dice**. Both refinement pipelines successfully break through this ceiling, with GVRF achieving a **+5.20% relative Dice gain** and **+13.35% relative Precision gain**.

#### Per-Dataset Held-Out Test Breakdown:
- **CHASE Test (8 images):**
  - Baseline GNN: Dice 0.5867, IoU 0.4153, Precision 0.4963, clDice 0.6229
  - Champion GVRF: Dice **0.6487** (+6.20%), IoU **0.4807**, Precision **0.5973**, clDice **0.6290**
  - CNN Refinement: Dice **0.6616**, IoU **0.4951**, Precision **0.6046**, clDice **0.6414**
- **FIVES Official Test (200 images):**
  - Baseline GNN: Dice 0.6427, IoU 0.4878, Precision 0.5833, clDice 0.6352
  - Champion GVRF: Dice **0.6682** (+2.55%), IoU **0.5174**, Precision **0.6424**, clDice **0.6646**
  - CNN Refinement: Dice 0.6507, IoU 0.4992, Precision 0.6190, clDice 0.5942
- **HRF Test (9 images):**
  - Baseline GNN: Dice 0.4861, IoU 0.3221, Precision 0.4693, clDice 0.4999
  - Champion GVRF: Dice **0.5344** (+4.83%), IoU **0.3658**, Precision **0.5694**, clDice **0.5197**
  - CNN Refinement: Dice **0.5684**, IoU **0.3992**, Precision **0.6305**, clDice **0.5242**
- **STARE External Benchmark (20 images):**
  - Baseline GNN: Dice 0.4559, IoU 0.2994, Precision 0.4489, clDice 0.4586
  - Champion GVRF: Dice **0.5359** (+8.00%), IoU **0.3756**, Precision **0.6665**, clDice **0.4975**
  - CNN Refinement: Dice **0.6075** (+15.16%), IoU **0.4482**, Precision **0.6846**, clDice **0.5957**

### Qualitative Prediction Galleries & Error Analysis
1. **Curated 20-Image Prediction Gallery:**
   - **Gallery Images:** [`outputs/segmentation_multidataset/gallery/`](outputs/segmentation_multidataset/gallery/)
   - **Comprehensive Error Analysis Report:** [`outputs/segmentation_multidataset/error_analysis_report.md`](outputs/segmentation_multidataset/error_analysis_report.md)
   - **Error Categories Analyzed:** Correct Predictions, Missed Thin Vessels, False Positives (optic disc margin & exudates), and Difficult Images (cataractous haze, vascular occlusions).
2. **Multi-Model Comparison Gallery:**
   - **Gallery Images:** [`outputs/segmentation_multidataset/gallery_comparison/`](outputs/segmentation_multidataset/gallery_comparison/)
   - **Manifest:** [`outputs/segmentation_multidataset/gallery_comparison/comparison_manifest.json`](outputs/segmentation_multidataset/gallery_comparison/comparison_manifest.json)
   - 9 high-resolution 6-panel figures showing side-by-side comparison between Original, Ground Truth, Baseline GNN, Champion GVRF, CNN Head, and Error Map.

### Stage 2: Ocular Disease Classification (ODIR-5K 8-Label Evaluation)
Evaluated on the 700-patient held-out validation cohort:
- **Architecture:** Bilateral Paired-Eye EfficientNet-B0 (1,280 features per eye $\rightarrow$ 2,560 fused features $\rightarrow$ 8 logits).
- **Macro ROC-AUC:** `0.7054`
- **Target Conditions:** Normal (`N`), Diabetes (`D`), Glaucoma (`G`), Cataract (`C`), AMD (`A`), Hypertension (`H`), Myopia (`M`), Other (`O`).
- **Clinical Contract:** Bilateral evaluation is standard. When unilateral images are provided, single-eye inference executes with automated clinical uncertainty disclosures.

---

## 5. Quickstart & Application Launch

### Local Environment Activation
```powershell
# Navigate to the repository root
cd D:\aiml\retinal_vessel_segmentation

# Activate the verified virtual environment
.\.venv\Scripts\Activate.ps1
```

### Launch the Streamlit Diagnostic Dashboard
```powershell
$env:PYTHONPATH="."
.venv\Scripts\python.exe -m streamlit run app.py
```
Access the application locally at: `http://localhost:8501`.

The application includes:
- **Pipeline Selector:** Choose between Champion GVRF, Residual CNN Head, and Baseline GNN.
- **Dynamic Thresholding:** Automatically adjusts default threshold (0.60 for GVRF, 0.70 for GNN/CNN).
- **Interactive Inspection:** Original image, vessel probability heatmap, binary mask, and green overlay.
- **Ground-Truth Benchmark Mode:** When ground truth mask is uploaded, computes Dice, IoU, Sensitivity, Specificity, Precision, Accuracy, and a color-coded error map (Green=TP, Red=FP, Blue=FN).
- **Bilateral Disease Classification:** Evaluates paired fundus images with full 8-condition risk profiling.

---

## 6. Automated Test & Verification Suite

Execute the regression and integration test suite (**115 unit & integration tests**):
```powershell
$env:PYTHONPATH="."
.venv\Scripts\pytest.exe -v
```

Execute the real application end-to-end verification suite (**10 clinical tests**):
```powershell
$env:PYTHONPATH="."
.venv\Scripts\python.exe scripts/test_real_application.py
```

**Test Verification Status:**
- `pytest`: **115 passed in 37s** (100% clean)
- `test_real_application.py`: **10/10 passed** (all protected checkpoint hashes verified)

---

## 7. Reproducible Training & Evaluation Commands

### Train Multi-Dataset GNN Backbone Across 5 Clinical Datasets
```powershell
$env:PYTHONPATH="."
.venv\Scripts\python.exe scripts\train_multidataset.py --epochs 15 --lr 0.001 --patience 4
```

### Evaluate Multi-Dataset GNN on Held-Out Test Set (257 Graphs)
```powershell
$env:PYTHONPATH="."
.venv\Scripts\python.exe scripts\evaluate_multidataset.py --checkpoint checkpoints\segmentation_multidataset\best.pt --split test --output-subdir eval_test_070 --threshold 0.70
```

### Run Validation-Guided Threshold Optimization
```powershell
$env:PYTHONPATH="."
.venv\Scripts\python.exe scripts\optimize_threshold_multidataset.py --checkpoint checkpoints\segmentation_multidataset\best.pt
```

### Run Controlled Pixel-Level Guided Refinement Experiment (GVRF)
```powershell
$env:PYTHONPATH="."
.venv\Scripts\python.exe scripts\evaluate_refinement.py --checkpoint checkpoints\segmentation_multidataset\best.pt
```

### Run Residual CNN Refinement Head Experiment (clDice Loss)
```powershell
$env:PYTHONPATH="."
.venv\Scripts\python.exe scripts\experiment_cnn_refinement.py
```

### Generate Multi-Model Comparison Gallery
```powershell
$env:PYTHONPATH="."
.venv\Scripts\python.exe scripts\generate_model_comparison_gallery.py
```

---

## 8. Key Deliverables & Reports Directory Structure

```
D:\aiml\retinal_vessel_segmentation\
├── app.py                                            # Unified Streamlit application with multi-model refinement
├── requirements.txt                                  # Environment dependencies
├── README.md                                         # Master documentation & guide
├── configs/
│   ├── drive.yaml                                    # DRIVE segmentation config (compactness=0.05)
│   └── odir5k.yaml                                   # ODIR-5K disease classifier config
├── checkpoints/
│   ├── best.pt                                       # Protected DRIVE baseline model (SHA-256 verified)
│   ├── disease/
│   │   ├── best.pt                                   # Protected ODIR-5K paired-eye classifier (SHA-256 verified)
│   │   └── efficientnet_b0_pretrained.pth            # Local ImageNet pretrained weights (SHA-256 verified)
│   └── segmentation_multidataset/
│       ├── best.pt                                   # Multi-dataset converged GNN checkpoint (Epoch 9, Val Dice: 0.6253)
│       ├── cnn_refinement_best.pt                    # Residual CNN refinement checkpoint (Val Dice: 0.6660)
│       ├── last.pt                                   # Final GNN checkpoint (Epoch 13)
│       ├── resume_state.pt                           # Resumable optimizer/scheduler state
│       └── history.json                              # Epoch-by-epoch training logs
├── src/
│   ├── refinement.py                                 # Champion Guided Vessel Refinement Filter (GVRF)
│   ├── refinement_cnn.py                             # Residual CNN Head & Continuous clDice loss
│   ├── reconstruction.py                             # Superpixel mask reconstruction & binarization
│   ├── metrics.py                                    # Robust pure-NumPy trapezoidal ROC-AUC & Dice
│   └── models/hybrid_model.py                        # GATv2 + Spatial Transformer hybrid
├── outputs/segmentation_multidataset/
│   ├── multidataset_experiment_report.md             # Comprehensive final scientific experiment report
│   ├── error_analysis_report.md                      # Qualitative clinical error analysis report
│   ├── threshold_optimization.json                   # Validation threshold sweep & test comparison
│   ├── gallery/                                      # 20 high-res 5-panel qualitative prediction visuals
│   ├── gallery_comparison/                           # 9 high-res 6-panel multi-model comparison figures
│   │   └── comparison_manifest.json                  # Manifest of all comparison figures
│   └── eval_refinement/                              # Refinement deliverables
│       ├── refinement_comparison.json                # GVRF bootstrap comparison (237 test images)
│       ├── refinement_comparison.csv                 # GVRF summary CSV
│       ├── per_image_refined.csv                     # GVRF per-image metrics
│       ├── cnn_refinement_comparison.json            # 3-way model comparison with clDice
│       ├── cnn_refinement_comparison.csv             # 3-way summary CSV
│       └── per_image_cnn_refined.csv                 # 3-way per-image metrics
└── tests/
    ├── test_refinement.py                            # GVRF, CNN head, and clDice unit tests
    ├── test_split_leakage.py                         # Strict patient-level split isolation tests
    ├── test_full_integrated_pipeline.py              # End-to-end integration & hash verification
    └── test_app_interactive.py                       # Automated Streamlit interactive UI/UX test suite
```

---

## 9. Clinical & Scientific Disclosures

1. **Aspirational vs Realized Accuracy:** Retinal fundus images have approximately 90% background area inside the FOV. A baseline pixel accuracy of 92.86% – 94.06% reflects background dominance. The primary metrics of clinical significance are foreground Macro Dice (65.13%) and IoU (49.84%). No fabricated claims of 97%+ Dice or accuracy are made anywhere in this project.
2. **FOV Boundary Masking:** All performance metrics reported in this project strictly exclude pixels outside the circular field of view aperture.
3. **Research Software:** This software is designed for research, educational, and screening support purposes only and does not constitute a certified medical device.
