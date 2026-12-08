# Veterinary radiograph species classifier (cat vs dog)

PyTorch code for patient-level train/validation/test splits, DICOM preprocessing, and comparative experiments (ResNet-18, DenseNet-121, EfficientNet-B0, CBAM) on grayscale radiographs.

**DICOM images are not included** in this repository. You must obtain data under your own institutional agreement and point `--data_root` at a folder with:

```
data_root/
  Pisici/          # cats (label 1)
    Patient <id>/<instance_uid>   # local hospital layout (not renamed)
  Catei/           # dogs (label 0)
    Patient <id>/<instance_uid>
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install CPU or CUDA builds of PyTorch from [pytorch.org](https://pytorch.org) if the defaults above do not match your hardware.

OpenCV (`opencv-python-headless`) is required for experiment **M6** (offline CLAHE).

## Splits

`splits_vet_dataset_patient.json` is a **fixed patient-level split** (seed 42) for reproducibility.

- Paths in the JSON are **anonymized** (`pt_*` / `im_*` SHA-256 codes), not raw patient numbers or DICOM instance UIDs.
- At runtime, paths are mapped to files under `--data_root` via `dataset_utils.build_path_lookup()`.

If the split file does not match your local tree, training scripts can regenerate splits (same logic) when you pass a writable `--splits_file` (saved anonymized by default).

## Training (main comparison pipeline)

```bash
python train_vet_classifier.py \
  --experiment M0 \
  --data_root /path/to/vet_dataset \
  --output_dir ./outputs/M0 \
  --cache_dir ./cache_dicom_uint8
```

List experiment codes: `python train_vet_classifier.py --list_experiments`

`train_catdog.py` is the shared training step. The comparison entry point is `train_vet_classifier.py`.

## Analysis utilities

| Script | Purpose |
|--------|---------|
| `gradcam.py` | Grad-CAM heatmaps from a checkpoint + predictions CSV |
| `compare_inference_statistics.py` | Bootstrap / McNemar across runs |
| `plot_comparison_models.py` | Bar charts from `metrics.json` |
| `analyze_test_patient_errors.py` | Cross-model patient error table |
| `export_table_dataset_demographics.py` | Demographics table from `dataset_statistics.json` |
| `export_table_test_metrics.py` | Test metrics table from `metrics.json` |

Checkpoints (`*.pt`) are not in this repository. They stay available on request.

## Submission package

The anonymized outputs used for the submitted manuscript are under `submission/`. Radiographs are not in this repository and are not public.

```bash
python submission/cv_analysis.py check
```

That command recomputes Tables 5, 6, 8, 9, S1, and S2, plus the cross-validation Holm family, from the files already in `submission/`. It does not need the images. Primary cross-validation tables use the frozen training labels. Amendment 7 (one animal rescored as dog) is written as sensitivity tables and is checked beside the primary values.

| Path | Contents |
|------|----------|
| `submission/configs/` | M0–M10 definitions and `best_lr_selection.json` |
| `splits_vet_dataset_patient.json` | Fixed patient split, seed 42 |
| `cv_primary_splits/folds_rep{0,1,2}.json` | Five animal folds × three repetitions, seeds 42, 43, 44 |
| `submission/splits/fixed_split_bootstrap_order.csv` | Anonymized test-animal order used for the fixed-split bootstrap |
| `submission/labels/corrected_labels.csv` | Folder label, corrected label, `corrected`, `excluded` |
| `submission/labels/evaluation_label_override.csv` | Amendment 7 sensitivity override (`pt_fbfe…` → dog) |
| `submission/predictions/fixed_split_m0_m10.csv` | M0–M10 image scores on the fixed split |
| `submission/predictions/cv_m0_m2.csv` | M0–M2 out-of-fold scores, with repetition and fold |
| `submission/metadata/s3_image_categories.csv` | Derived subset, region, and projection only |
| `submission/tables/cv_primary_means.csv`, `cv_holm.csv`, `table_s2_region_species.csv` | Primary CV (frozen labels) |
| `submission/tables/*_eval_dog.csv` | Amendment 7 sensitivity |
| `submission/tables/` | Other result tables as CSV |
| `ANALYSIS_PLAN_CV.md`, `cv_primary.py` | Confirmatory cross-validation |

Labels are `0` dog and `1` cat. A predicted class is cat when `P(cat)` is at least 0.5. The two excluded animals are `Catei/pt_00d90065c2cd8f8f` and `Catei/pt_042c7306aecfaf12`. Primary scoring keeps `Pisici/pt_fbfe5e92c1b110ea` as cat, the frozen training label. Amendment 7 scores that animal as dog at evaluation only; the fold files were not rewritten and there was no retraining.

The cross-validation plan and its folds were frozen before training at commit `a292c422a4fe2e449699a985e49f8be6b1065232` of https://github.com/madalina-gabriela/vet-header-study (“Declare the three-repetition confirmatory cross-validation and freeze its animal-level folds before training”). `ANALYSIS_PLAN_CV.md` in this repository also contains Amendment 7. Fixed-split learning rates were chosen on validation macro-F1 from `{1e-4, 3e-4}`, seed 42. Cross-validation seeds are `42 + repetition`. Bootstrap: 5000 animal resamples, NumPy Generator seed 42, percentile interval 2.5–97.5. Holm is limited to M1−M0 and M2−M0 on animal accuracy and animal AUC.

Analysis environment for these tables: Python 3.12.3, torch 2.11.0+cu130, torchvision 0.26.0+cu130, NumPy 2.4.3, scikit-learn 1.8.0, SciPy 1.17.1, pydicom 3.0.2, Pillow 12.1.1, OpenCV 5.0.0, Matplotlib 3.10.8. The cross-validation training itself ran on a Colab GPU. Rebuilding the anonymized files from a local archive is `python submission/cv_analysis.py prepare` with `--data_root`, `--comparison_dir`, `--cv_dir`, and `--study_dir`. That archive is not published.

## External validation

The published feasibility study **does not include external multi-center validation**.

## Ethics and data use

Radiographs were collected under third-party hospital governance. Do not redistribute DICOM or derived caches publicly. This repository contains code, anonymized split definitions, and anonymized prediction tables. It does not contain the radiographs.

## License

Code is provided for research reproducibility.
