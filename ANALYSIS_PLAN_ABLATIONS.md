# Ablations in the repeated animal-level cross-validation

Written before any run of this analysis. Commit this file before training.

- **Question.** Q2: attention, initialization, augmentation, and input geometry on ResNet-18.
- **Configurations.** M3 (CBAM), M4 (random initialization, last block trained), M5 (no augmentation), M7 (full-image resize, no RandomResizedCrop), each against M0.
- **Not run.** M6 (needs a separate CLAHE cache), M8, M9, and M10. They stay exploratory, on the fixed split only.
- **Choice of configurations.** One per factor of Q2. It was made after the fixed-split results were known and at the request of a reviewer.
- **Folds, labels, seeds, recipe.** Those of `cv_primary.py`, unchanged: 185 animals, five folds, three repetitions (seeds 42, 43, 44), corrected labels fixed before the primary analysis.
- **Learning rate.** 3e-4 for every ablation, the value of M0, so that no contrast includes a change of learning rate. It was not tuned for the ablations; M3 and M4 had selected 1e-4 on the fixed split.
- **Reference.** The existing out-of-fold predictions of M0. M0 is not retrained.
- **Endpoint.** Animal-level accuracy, mean of the three repetitions; ROC-AUC, image accuracy, and image macro-F1 are secondary.
- **Uncertainty.** Paired animal bootstrap, 5000 resamples, seed 42, percentile 95% interval; two-sided bootstrap p value; Holm over the four accuracy comparisons.
- **Label sensitivity.** Repeated with `Pisici/pt_fbfe5e92c1b110ea` scored as a dog.
- **Reporting.** All four contrasts are reported, whatever the result.
