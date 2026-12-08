# Confirmatory cross-validation

Declared before any training run of this analysis. The repetition count below is fixed at three and is not changed after training starts. No repetition count was committed before this file. Training is not run on this laptop. The declared runs are for a Colab GPU.

This cross-validation is the primary analysis. The earlier M0–M10 rescoring on the fixed split is secondary, and is described only as models trained on original labels, evaluated on corrected labels.

## 1. Cohort and labels

The cohort is 185 animals and 587 images. The archive has 187 animals and 592 images. The two animals left out are the adjudicated indeterminate cases, `Catei/Patient 38` (`Catei/pt_00d90065c2cd8f8f`, 3 images) and `Catei/Patient 17` (`Catei/pt_042c7306aecfaf12`, 2 images). Every image of a kept animal stays with that animal. The fold files were written only after these counts matched. Nothing was dropped or added to force the count.

Both indeterminate animals are entirely in the TRAIN partition of the old split `splits_vet_dataset_patient.json` (byte-identical to the patient split shipped with this code) and are excluded everywhere. `Catei/Patient 38` is case A09 (folder Dog, header Rodent). `Catei/Patient 17` is case A13 (folder Dog, header Cat, sheet note indeterminate/dog).

The training, internal-validation, and evaluation label is the adjudicated species. The 12 archive-folder corrections are applied (folder species replaced by the adjudicated species): dog→cat `Catei/Patient 27`, `Catei/Patient 32`, `Catei/Patient 60`, `Catei/Patient 99`; cat→dog `Pisici/Patient 9`, `Pisici/Patient 15`, `Pisici/Patient 33`, `Pisici/Patient 42`, `Pisici/Patient 47`, `Pisici/Patient 54`, `Pisici/Patient 70`, `Pisici/Patient 76`. After those corrections the 185 animals are 105 dogs and 80 cats. The original folder label is stored as `y_folder` (0 = dog / `Catei`, 1 = cat / `Pisici`) and is reference only. It is not the loss target and it is not the evaluation target.

Class weights are computed inside each fold from the internal-training animals only. Internal-validation animals are excluded. With \(N\) those animals and \(n_c\) the number of them of class \(c\),

\[
w_c = N / (2 n_c).
\]

\(N\) and \(n_c\) count animals, not images. On these folds the internal-training set is 71 dogs and 54 cats in every fold (\(N = 125\)), so the weights are 0.8803 for dogs and 1.1574 for cats. Section 3.4 of the fixed-split study used the same formula on images. This confirmatory run uses animals, because the split and the primary endpoint are animal-level.

The folder-label effect analysis is not repeated. It stays in the secondary corrected-label evaluation already saved.

## 2. Splits

Five external folds, on animals, stratified by adjudicated species. Images are never assigned independently of their animal. Each held-out fold is 37 animals (21 dogs and 16 cats).

Three repetitions are declared: rep 0, 1, and 2. The split seed, the internal-validation seed, and the training seed are all `42 + rep` (42, 43, and 44). This laptop has no NVIDIA GPU (`nvidia-smi` is absent and `torch.cuda` is false), so a three-repetition CPU run was not the plan. Three repetitions are realistic on a Colab GPU, and that is the count fixed here. It is not revised after training starts.

Inside each training fold, about 15% of the training animals are the internal validation set. The draw is `train_test_split` with `test_size=0.15`, stratified by adjudicated species, on animals. That call uses the ceiling of 15%, so the internal validation set is 23 animals (13 dogs and 10 cats), which is 15.5% of the 148 training animals. The same seed is used for every configuration. The assignment is stored in `folds_rep{r}.json` and is not redrawn when a model is trained. Internal validation is used only for the already fixed learning rate's checkpoint and for early stopping. It is not used to choose the learning rate again, and it is not a test set.

The same folds are used for every configuration.

Image counts for the held-out fold, then the internal-training and internal-validation images, are:

| Rep | Fold | Held-out animals | Held-out images | Internal-train images | Internal-val images |
|-----|------|------------------|-----------------|-----------------------|---------------------|
| 0 | 0 | 37 | 120 | 381 | 86 |
| 0 | 1 | 37 | 114 | 384 | 89 |
| 0 | 2 | 37 | 117 | 392 | 78 |
| 0 | 3 | 37 | 126 | 393 | 68 |
| 0 | 4 | 37 | 110 | 390 | 87 |
| 1 | 0 | 37 | 118 | 399 | 70 |
| 1 | 1 | 37 | 115 | 406 | 66 |
| 1 | 2 | 37 | 118 | 391 | 78 |
| 1 | 3 | 37 | 118 | 398 | 71 |
| 1 | 4 | 37 | 118 | 389 | 80 |
| 2 | 0 | 37 | 89 | 430 | 68 |
| 2 | 1 | 37 | 140 | 381 | 66 |
| 2 | 2 | 37 | 122 | 398 | 67 |
| 2 | 3 | 37 | 128 | 384 | 75 |
| 2 | 4 | 37 | 108 | 417 | 62 |

Held-out images sum to 587 in each repetition. Internal-train animals are 125 and internal-val animals are 23 in every fold.

## 3. What is trained

Confirmatory, this run: M0 ResNet-18, M1 DenseNet-121, and M2 EfficientNet-B0, under the same recipe. Repetition 0 is started first, in the order M0, then M2, then M1. Repetitions 1 and 2 use the same command with `--rep 1` and `--rep 2` and are not part of the first launch.

Learning rates are fixed from the original split's validation choice, not from the test set and not re-chosen per fold: M0 and M1 3e-4, M2 1e-4.

Exploratory, and not started: M7 (letterbox) and M3 (CBAM).

M4, M5, M6, M8, M9, and M10 are not retrained. M9 and M10 stay post hoc.

## 4. Recipe

The trainer is the existing two-phase loop (`train_one_epoch`, `evaluate_loader`, `build_architecture`, `set_training_phase`, `make_transforms`), not a new optimization schedule.

- Input: 224 × 224, one channel, grayscale ImageNet normalization, first convolution averaged over the three pretrained input channels. Offline conversion is the existing modality LUT, VOI LUT, MONOCHROME1 inversion, and 1st–99th percentile scaling to 8-bit.
- Train geometry for M0, M1, and M2: RandomResizedCrop, horizontal flip, affine, blur, autocontrast, and the existing noise, as in the center-crop recipe. Evaluation images use Resize(257), CenterCrop(224), and no augmentation.
- Optimizer: AdamW, weight decay 5e-4, no learning-rate schedule. Batch size 16.
- Loss: weighted cross-entropy, label smoothing 0.05, with the animal-level weights in section 1.
- At most 50 epochs. Epochs 1–5 train the classification head only. At epoch 6 a new AdamW optimizer is created, without carrying head-phase moments, and the last block is unfrozen: ResNet `layer4` + `fc`, DenseNet `denseblock4` + `norm5` + `classifier`, EfficientNet `features.6`–`features.8` + `classifier`.
- Early stopping: patience 10 on internal-validation macro-F1, and only a strict improvement resets the counter. The counter does not reset when phase 1 switches to phase 2. The checkpoint with the highest validation macro-F1 is kept. That validation macro-F1 is computed without test-time flipping, as in the existing training loop. Gradient clipping at 1.0 is applied only in the fine-tune phase, as in that loop.
- `model.train()` is the call already inside `train_one_epoch`, including while the backbone is frozen, so batch-normalization running statistics still update.
- Inference, for the saved out-of-fold scores only: \(p_{\mathrm{cat}}\) is the mean of the softmax probability of the image and of its horizontal flip. The animal score is the mean of those image scores. The animal is called cat if that mean is at least 0.5.
- Python, NumPy, and PyTorch seeds are fixed to `42 + rep`, and the launch command sets `PYTHONHASHSEED` to the same value. Training is specified for a Colab CUDA GPU. Bitwise GPU determinism was not verified.

## 5. Outputs

One set per configuration and repetition, under `vet_header_study/outputs/cv_primary/`. Existing `test_comparison` results are not written.

Per image, out-of-fold only (`rep{r}/{config}/predictions_images.csv`): `image_id`, `animal_id`, `rep`, `fold`, `config`, `y_adjudicated`, `y_folder`, `p_cat`, and `region`. `region` is the DICOM `BodyPartExamined` value. An empty tag stays empty. No region is filled in from another header field.

Per fold (`rep{r}/{config}/runs.csv`, with the epoch history in `fold_{k}/run.json`): learning rate, chosen epoch, validation macro-F1, training time, and seed. Training time is the epoch loop only. It does not include checkpoint saving or the flipped out-of-fold pass.

A package-version file is written at `rep{r}/package_versions.txt` and copied into each configuration directory when that configuration starts.

Fold membership itself is `cv_primary_splits/folds_rep{r}.json`: each animal's external fold, and, for every external fold, which training animals are internal train and which are internal validation.

## 6. Analysis

Primary metrics are animal accuracy and animal AUC, from out-of-fold predictions. Each animal is predicted once per repetition. The reported value is the mean across the three repetitions. Animal AUC uses the animal-level mean \(p_{\mathrm{cat}}\), with cat as the positive class. Animal accuracy uses the 0.5 threshold.

Primary comparisons, declared in advance and not marked exploratory: M1−M0 and M2−M0, each on animal accuracy and on animal AUC. That is a family of four tests.

Uncertainty is a bootstrap over animals, 5000 resamples, seed 42. Animals are drawn with replacement, and all of an animal's images stay with that draw. Paired differences use the same resamples. For each resample, each repetition is scored on the drawn animals, and the replicate is the mean of the three repetition scores. The 95% interval is the 2.5 and 97.5 percentiles of those replicates. A two-sided bootstrap p-value is the usual twice-the-smaller-tail probability on the same replicates, and Holm correction is applied across the four primary tests. A resample with a single class is dropped for AUC only; the number dropped is reported, and the paired AUC comparison uses the retained resamples, which do not depend on the model.

Equivalence for "no advantage" uses a margin of ±5 percentage points on animal accuracy, declared now. No equivalence margin is declared for AUC. "No demonstrable advantage" is allowed only when the paired interval lies entirely inside the margin. A non-significant test is not that statement.

Secondary endpoints are image accuracy and image macro-F1, reported as the mean ± standard deviation across the three repetitions, and training time on the same summary.

Region: accuracy per region group, with an animal bootstrap interval (same 5000 resamples and seed 42; these intervals are not in the Holm family); a species × region table; and a sensitivity analysis that drops near-monospecies regions. The example of a near-monospecies region is skull, with 13 dogs and 3 cats. Region strings stay the raw `BodyPartExamined` values. Tables group them with the existing header-audit mapping (limbs, spine including tail, trunk, skull). Strings that mapping does not recognize stay in an unmapped row. The species × region table reports image counts and the number of animals with at least one image in the group, by adjudicated species. Region accuracy is image accuracy inside the group; the interval resamples animals and keeps every image of a drawn animal that falls in the group. In the sensitivity analysis, a group is near-monospecies when one adjudicated species contributes fewer than 5 of its animals or fewer than 20% of them. Those images are removed and animal accuracy and animal AUC are recomputed; animals left with no images are omitted from that sensitivity analysis only.

Persistent errors are animals whose animal-level decision is wrong in every repetition and in every one of M0, M1, and M2. They are listed against the adjudicated label. `y_folder` may be shown beside that list as reference and is not a second ground truth.

## Amendment 7 — 2026-12-06 (evaluation-only correction, after training)

Methods: one animal's label was corrected after training; applied at evaluation only. In the published tables the frozen training label remains primary; the dog evaluation label is a sensitivity analysis.

The animal is `Pisici/pt_fbfe5e92c1b110ea`, with one dorsoventral thorax image (`im_e30fabbfd38d7163`). Adjudication case A10 called this animal a cat, with empty notes. That cat label is the training label (`y_adjudicated` = 1). The evaluation label for this one animal is dog (`y_evaluation` = 0). The archive folder stays `Pisici` and `y_folder` stays cat (1). Frozen fold files are not rewritten. Predictions CSVs are not rewritten. There is no retraining. The training cohort remains 105 dogs and 80 cats. Under the sensitivity evaluation label, the scored cohort is 106 dogs and 79 cats.

The correction rests on the station field, which records the species as dog, and on the breed field in the same header, which records a dog breed. The raw header value is not copied here. The models afterwards flagged the animal: the animal score was a dog call in every repetition and every configuration.

This animal was wrong in every repetition and every configuration under the training label. It is correct in every repetition and every configuration under the evaluation label. Animal accuracy increases by 1/185 at every configuration and every repetition. Paired animal-accuracy differences between configurations are unchanged. The evaluation override is `outputs/cv_primary/analysis/evaluation_label_override.csv`. Animal AUC and animal macro-F1 under the evaluation label are written beside the original tables as `outputs/cv_primary/analysis/*_eval_dog.csv`.
