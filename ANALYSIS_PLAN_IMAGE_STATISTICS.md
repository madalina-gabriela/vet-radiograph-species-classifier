# Baseline on simple image statistics

Written before any run of this analysis. Commit this file before running the script.

- **Question.** How well can species be predicted without a neural network, from global properties of the image (Reviewer 2, comment 4)?
- **Input.** The 8-bit images used by the networks (`dicom_preprocess.py`), averaged down to 288 x 288.
- **Features, 15 per image.** Mean, standard deviation, and percentiles 5, 25, 50, 75, 95 of the intensity; entropy; mean gradient; Otsu threshold; share of the image above the threshold; width, height, and area share of the box that holds the middle 96% of these pixels; mean intensity above the threshold.
- **Models.** L2 logistic regression, C = 1, balanced classes, standardized features, no tuning. (A) image statistics; (B) image statistics plus tube voltage and exposure, if these tags are present.
- **Folds, labels.** Those of the primary cross-validation: 185 animals, five folds, three repetitions, planned labels. Fitted on all training animals of a fold.
- **Score of an animal.** Mean probability over its images, threshold 0.5.
- **Endpoint.** Animal-level ROC-AUC; accuracy is secondary. Mean of three repetitions, 95% animal bootstrap (5000 resamples, seed 42). Paired differences M0 - A and M2 - A.
- **Label sensitivity.** Repeated with `Pisici/pt_fbfe5e92c1b110ea` scored as a dog.
- **Reporting.** Both models are reported, whatever the result. The analysis is descriptive.
