#!/usr/bin/env python3
"""Key ablations (M3, M4, M5, M7) in the existing repeated animal-level CV.

Reuses cv_primary.py unchanged: same folds, corrected labels, seeds and recipe.
Every ablation uses the learning rate of the M0 reference (3e-4), so a contrast
with M0 is not confounded with the learning rate. M6 is not included because
cv_primary.py loads the default DICOM cache, not the CLAHE cache.

Commit the plan (configurations, learning rate, metrics) BEFORE the first run.

    for r in 0 1 2; do
      PYTHONHASHSEED=$((42+r)) python cv_ablation.py train --rep $r \
          --configs M3 M4 M5 M7 --data_root /path/to/vet_dataset_anon \
          --out_dir outputs/cv_ablation
    done

Add --dry_run to check the setup without training.
"""
import cv_primary

ABLATIONS = ("M3", "M4", "M5", "M7")
cv_primary.ALLOWED_CONFIGS = ABLATIONS
cv_primary.FIXED_LR = {code: 3e-4 for code in ABLATIONS}

if __name__ == "__main__":
    cv_primary.main()
