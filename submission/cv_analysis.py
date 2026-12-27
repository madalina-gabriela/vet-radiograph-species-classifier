#!/usr/bin/env python3
"""Anonymized submission tables for the fixed split and the three-repetition CV.

`prepare` reads a local DICOM archive and the training outputs, and writes only
anonymized identifiers. `check` recomputes the bootstrap, the Holm family, the
region table, and Table S1 from those files. Radiographs are not part of this
repository.

Labels: 0 = dog, 1 = cat. A predicted class is cat when P(cat) is at least 0.5.
The animal score is the mean of its image scores. Bootstrap: 5000 animal
resamples, numpy Generator seed 42, animals sorted by anonymized id, one
integers() draw shared by every model. A replicate is the mean of the three
repetition scores in the CV, and the single-run score on the fixed split.
The 95% interval is the 2.5 and 97.5 percentiles. Holm is the four-test family
M1−M0 and M2−M0 on animal accuracy and animal AUC. Cross-validation draws sort
animals by the anonymized id. The fixed-split draws use the order in
splits/fixed_split_bootstrap_order.csv, which is the archive-key order stored
only as anonymized ids, so the published intervals can be recomputed.

Primary CV tables use the frozen training labels (the twelve folder corrections;
Pisici/pt_fbfe5e92c1b110ea stays cat). Amendment 7 (that animal scored as dog)
is a sensitivity analysis written beside the primary tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUB = Path(__file__).resolve().parent
N_BOOT = 5000
SEED = 42
REPS = (0, 1, 2)
CV_CONFIGS = ("M0", "M1", "M2")
FIXED_CONFIGS = tuple(f"M{i}" for i in range(11))
PRIMARY = (("M1-M0", "animal_accuracy"), ("M1-M0", "animal_auc"), ("M2-M0", "animal_accuracy"), ("M2-M0", "animal_auc"))
ACC_MARGIN = 0.05
EVAL_ANIMAL = "Pisici/pt_fbfe5e92c1b110ea"
EVAL_IMAGE = "im_e30fabbfd38d7163"

# Archive folders whose adjudicated species replaces the folder label.
DOG_TO_CAT = ("Catei/Patient 27", "Catei/Patient 32", "Catei/Patient 60", "Catei/Patient 99")
CAT_TO_DOG = (
    "Pisici/Patient 9",
    "Pisici/Patient 15",
    "Pisici/Patient 33",
    "Pisici/Patient 42",
    "Pisici/Patient 47",
    "Pisici/Patient 54",
    "Pisici/Patient 70",
    "Pisici/Patient 76",
)
EXCLUDED = ("Catei/Patient 38", "Catei/Patient 17")


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5], method="linear")
    return float(low), float(high)


def two_sided_tail_p(replicates: np.ndarray) -> float:
    # Paired replicates that are exactly zero can be stored as +/-1e-17. Without
    # rounding, such ties are counted on one side only and p is slightly too small.
    replicates = np.round(replicates, 12)
    n = int(replicates.size)
    n_le = int(np.sum(replicates <= 0.0))
    n_ge = int(np.sum(replicates >= 0.0))
    return float(min(1.0, 2.0 * min(n_le / n, n_ge / n)))


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        val = min(1.0, (m - rank) * p_values[index])
        running = max(running, val)
        adjusted[index] = running
    return adjusted


def auc_mann_whitney(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(y.size, dtype=float)
    start = 0
    while start < y.size:
        end = start + 1
        while end < y.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    sum_pos = float(ranks[y == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def class_f1(y: np.ndarray, pred: np.ndarray, label: int) -> float:
    tp = int(np.sum((pred == label) & (y == label)))
    fp = int(np.sum((pred == label) & (y != label)))
    fn = int(np.sum((pred != label) & (y == label)))
    precision = 0.0 if tp + fp == 0 else tp / (tp + fp)
    recall = 0.0 if tp + fn == 0 else tp / (tp + fn)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return 0.5 * (class_f1(y, pred, 0) + class_f1(y, pred, 1))


def region_of(desc: str) -> str:
    """Four regions from the data-quality audit. Hip radiographs are caudal."""
    t = (desc or "").lower()
    if not t or t.strip() == "other":
        return "unspecified"
    if any(k in t for k in ("craniu", "maxilar", "mandib")):
        return "skull"
    if any(k in t for k in ("lombar", "lombara", "coada", "tail", "abdomen", "stomac", "intestin", "uterin", "sold", "cader")):
        return "caudal_trunk"
    if any(k in t for k in ("cervical", "torac", "thorac", "pulm", "bronh", "bronch", "angiocard", "laringe")):
        return "thoracic_trunk"
    if any(
        k in t
        for k in (
            "genunchi",
            "femur",
            "cot",
            "coaps",
            "carpo",
            "tarso",
            "humero",
            "radio",
            "cubito",
            "umar",
            "umãr",
            "pelv",
            "tibia",
            "perone",
            "picior",
            "laba",
            "labã",
        )
    ):
        return "limbs"
    return "unspecified"


def projection_of(desc: str) -> str:
    t = (desc or "").lower()
    if "ventrodorsal" in t or re.search(r"\bvd\b", t):
        return "ventrodorsal"
    if "dorsoventral" in t or re.search(r"\bdv\b", t):
        return "dorsoventral"
    if "lateral" in t:
        return "lateral"
    return "unspecified"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise SystemExit(f"no rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def animal_draws(animal_ids: list[str]) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    return rng.integers(0, len(animal_ids), size=(N_BOOT, len(animal_ids)))


def prepare(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT))
    from dataset_utils import anonymize_split_path, build_patient_records
    from experiment_registry import EXPERIMENTS
    import pydicom

    data_root = args.data_root.resolve()
    comparison = args.comparison_dir.resolve()
    cv_dir = args.cv_dir.resolve()
    study = args.study_dir.resolve()

    split = json.loads((ROOT / "splits_vet_dataset_patient.json").read_text(encoding="utf-8"))
    subset_of = {}
    for name in ("train", "val", "test"):
        for image_id, _label in split[name]:
            subset_of[image_id] = name

    flips = {key: 1 for key in DOG_TO_CAT}
    flips.update({key: 0 for key in CAT_TO_DOG})
    excluded = set(EXCLUDED)

    label_rows = []
    meta_rows = []
    for record in build_patient_records(data_root):
        folder_key = record.patient_key
        patient_id = anonymize_split_path(
            record.image_paths[0].resolve().relative_to(data_root).as_posix()
        ).rsplit("/", 1)[0]
        folder_label = int(record.label)
        is_excluded = folder_key in excluded
        if folder_key in flips:
            corrected = flips[folder_key]
            note = "adjudicated"
        elif is_excluded:
            corrected = ""
            note = "excluded"
        else:
            corrected = folder_label
            note = ""
        for image_path in record.image_paths:
            rel = image_path.resolve().relative_to(data_root).as_posix()
            full_id = anonymize_split_path(rel)
            image_id = full_id.rsplit("/", 1)[1]
            if full_id not in subset_of:
                raise SystemExit(f"image not in the fixed split: {full_id}")
            ds = pydicom.dcmread(str(image_path), stop_before_pixels=True, force=True)

            def field(tag: str) -> str:
                value = getattr(ds, tag, "")
                return "" if value is None else str(value).strip()

            desc = field("StudyDescription") or field("SeriesDescription") or field("BodyPartExamined")
            label_rows.append(
                {
                    "patient_id": patient_id,
                    "image_id": image_id,
                    "subset": subset_of[full_id],
                    "folder_label": folder_label,
                    "corrected_label": corrected,
                    "corrected": int(note == "adjudicated"),
                    "excluded": int(is_excluded),
                    "label_note": note,
                }
            )
            meta_rows.append(
                {
                    "patient_id": patient_id,
                    "image_id": image_id,
                    "subset": subset_of[full_id],
                    "region": region_of(desc),
                    "projection": projection_of(desc),
                }
            )
    if len(label_rows) != 592:
        raise SystemExit(f"expected 592 images, found {len(label_rows)}")
    write_csv(SUB / "labels" / "corrected_labels.csv", label_rows)
    write_csv(SUB / "metadata" / "s3_image_categories.csv", meta_rows)
    write_csv(
        SUB / "labels" / "evaluation_label_override.csv",
        [
            {
                "patient_id": EVAL_ANIMAL,
                "image_id": EVAL_IMAGE,
                "y_folder": 1,
                "y_adjudicated_at_training": 1,
                "y_evaluation": 0,
                "reason": (
                    "Amendment 7 sensitivity: station species and breed field record dog. "
                    "Primary tables keep the frozen training label (cat). Applied at evaluation "
                    "only; fold files and prediction CSVs are not rewritten; no retraining."
                ),
            }
        ],
    )

    order_rows = []
    patient_of_key = {}
    fixed_rows = []
    for code in FIXED_CONFIGS:
        selection = json.loads((comparison / code / "best_lr_selection.json").read_text(encoding="utf-8"))
        run = Path(selection["selected_run_dir"])
        predictions = json.loads((run / "predictions_detailed.json").read_text(encoding="utf-8"))
        for row in predictions:
            rel = str(Path(row["image_path"]).resolve().relative_to(data_root))
            full_id = anonymize_split_path(rel)
            patient_id = full_id.rsplit("/", 1)[0]
            image_id = full_id.rsplit("/", 1)[1]
            folder_label = int(row["true_label_id"])
            corrected = flips[row["patient_key"]] if row["patient_key"] in flips else folder_label
            fixed_rows.append(
                {
                    "model": code,
                    "seed": 42,
                    "patient_id": patient_id,
                    "image_id": image_id,
                    "folder_label": folder_label,
                    "corrected_label": corrected,
                    "p_cat": f"{float(row['prob_cat']):.10f}",
                    "predicted_class": int(row["pred_label_id"]),
                }
            )
            if code == "M0":
                patient_of_key[row["patient_key"]] = patient_id
    for _key, patient_id in sorted(patient_of_key.items()):
        order_rows.append({"patient_id": patient_id})
    write_csv(SUB / "predictions" / "fixed_split_m0_m10.csv", fixed_rows)
    write_csv(SUB / "splits" / "fixed_split_bootstrap_order.csv", order_rows)

    cv_rows = []
    for rep in REPS:
        for code in CV_CONFIGS:
            path = cv_dir / f"rep{rep}" / code / "predictions_images.csv"
            for row in read_csv(path):
                patient_id = row["animal_id"]
                image_id = row["image_id"].rsplit("/", 1)[1]
                corrected = int(row["y_adjudicated"])
                cv_rows.append(
                    {
                        "model": code,
                        "seed": 42 + rep,
                        "repetition": rep,
                        "fold": int(row["fold"]),
                        "patient_id": patient_id,
                        "image_id": image_id,
                        "folder_label": int(row["y_folder"]),
                        "corrected_label": corrected,
                        "p_cat": f"{float(row['p_cat']):.10f}",
                        "predicted_class": int(float(row["p_cat"]) >= 0.5),
                    }
                )
    write_csv(SUB / "predictions" / "cv_m0_m2.csv", cv_rows)

    protocol = {
        "img_size": 224,
        "channels": 1,
        "batch_size": 16,
        "optimizer": "AdamW",
        "weight_decay": 5e-4,
        "loss": "cross_entropy",
        "label_smoothing": 0.05,
        "class_weight_rule": "w_c = N / (2 n_c) on the training images of the fixed split",
        "max_epochs": 50,
        "head_only_epochs": 5,
        "early_stopping_patience": 10,
        "early_stopping_metric": "validation macro-F1, strict improvement",
        "learning_rate_candidates": [1e-4, 3e-4],
        "seed": 42,
        "split_file": "splits_vet_dataset_patient.json",
    }
    config_dir = SUB / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    for code, exp in EXPERIMENTS.items():
        payload = {"protocol": protocol, "experiment": exp}
        (config_dir / f"{code}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    best = {"seed": 42, "selection_rule": "maximum validation macro-F1; a tie keeps the first sorted learning-rate directory", "experiments": []}
    for code in FIXED_CONFIGS:
        selection = json.loads((comparison / code / "best_lr_selection.json").read_text(encoding="utf-8"))
        runs = []
        for run in selection["all_runs"]:
            runs.append(
                {
                    "learning_rate": run["lr"],
                    "best_val_macro_f1": run["best_val_macro_f1"],
                    "best_val_accuracy": run["best_val_acc"],
                    "selected_epoch": run["selected_epoch"],
                    "training_time_seconds": run["training_time_seconds"],
                }
            )
        best["experiments"].append(
            {
                "model": code,
                "selected_learning_rate": selection["selected_lr"],
                "selected_epoch": selection["selected_epoch"],
                "best_val_macro_f1": selection["best_val_macro_f1"],
                "training_time_seconds": selection["training_time_seconds"],
                "candidates": runs,
            }
        )
    (config_dir / "best_lr_selection.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")

    folds_out = ROOT / "cv_primary_splits"
    if folds_out.exists():
        shutil.rmtree(folds_out)
    folds_out.mkdir()
    for rep in REPS:
        payload = json.loads((study / "cv_primary_splits" / f"folds_rep{rep}.json").read_text(encoding="utf-8"))
        for item in payload.get("excluded", []):
            item.pop("archive_folder", None)
        (folds_out / f"folds_rep{rep}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(study / "cv_primary.py", ROOT / "cv_primary.py")
    shutil.copyfile(study / "ANALYSIS_PLAN_CV.md", ROOT / "ANALYSIS_PLAN_CV.md")
    print(f"prepared {len(label_rows)} labels, {len(fixed_rows)} fixed predictions, {len(cv_rows)} CV predictions")


def _group_fixed(rows: list[dict]) -> dict[str, dict[str, list[dict]]]:
    grouped: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        grouped.setdefault(row["model"], {}).setdefault(row["patient_id"], []).append(row)
    return grouped


def fixed_tables() -> None:
    rows = read_csv(SUB / "predictions" / "fixed_split_m0_m10.csv")
    grouped = _group_fixed(rows)
    order_path = SUB / "splits" / "fixed_split_bootstrap_order.csv"
    animals = [row["patient_id"] for row in read_csv(order_path)]
    if set(animals) != set(grouped["M0"]):
        raise SystemExit("fixed-split bootstrap order does not match the prediction file")
    index = {animal: i for i, animal in enumerate(animals)}
    draws = animal_draws(animals)
    y_animal = np.empty(len(animals), dtype=int)
    for animal, images in grouped["M0"].items():
        labels = {int(image["corrected_label"]) for image in images}
        if len(labels) != 1:
            raise SystemExit(f"{animal} has more than one corrected label")
        y_animal[index[animal]] = labels.pop()

    image_rows = {code: [] for code in FIXED_CONFIGS}
    for code in FIXED_CONFIGS:
        for animal in animals:
            image_rows[code].extend(grouped[code][animal])

    def image_arrays(code: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y, p, owner = [], [], []
        for row in image_rows[code]:
            y.append(int(row["corrected_label"]))
            p.append(float(row["p_cat"]))
            owner.append(index[row["patient_id"]])
        return np.asarray(y), np.asarray(p), np.asarray(owner)

    def animal_scores(code: str) -> np.ndarray:
        scores = np.empty(len(animals))
        for animal, images in grouped[code].items():
            scores[index[animal]] = float(np.mean([float(image["p_cat"]) for image in images]))
        return scores

    table6 = []
    table9 = []
    boot_image_acc = {}
    boot_image_f1 = {}
    boot_image_auc = {}
    boot_animal_acc = {}
    boot_animal_f1 = {}
    for code in FIXED_CONFIGS:
        y_img, p_img, owner = image_arrays(code)
        pred = (p_img >= 0.5).astype(int)
        scores = animal_scores(code)
        animal_pred = (scores >= 0.5).astype(int)
        n00 = np.bincount(owner[(y_img == 0) & (pred == 0)], minlength=len(animals)).astype(float)
        n01 = np.bincount(owner[(y_img == 0) & (pred == 1)], minlength=len(animals)).astype(float)
        n10 = np.bincount(owner[(y_img == 1) & (pred == 0)], minlength=len(animals)).astype(float)
        n11 = np.bincount(owner[(y_img == 1) & (pred == 1)], minlength=len(animals)).astype(float)
        acc_rep = np.empty(N_BOOT)
        f1_rep = np.empty(N_BOOT)
        auc_rep = np.empty(N_BOOT)
        animal_acc_rep = (animal_pred[draws] == y_animal[draws]).mean(axis=1)
        animal_f1_rep = np.empty(N_BOOT)
        animal_auc_rep = np.empty(N_BOOT)
        by_animal_y: list[np.ndarray] = []
        by_animal_p: list[np.ndarray] = []
        for i in range(len(animals)):
            mask = owner == i
            by_animal_y.append(y_img[mask])
            by_animal_p.append(p_img[mask])
        for b, drawn in enumerate(draws):
            counts = np.bincount(drawn, minlength=len(animals))
            a00 = float(counts @ n00)
            a01 = float(counts @ n01)
            a10 = float(counts @ n10)
            a11 = float(counts @ n11)
            total = a00 + a01 + a10 + a11
            acc_rep[b] = (a00 + a11) / total
            f1_rep[b] = 0.5 * (
                _f1_counts(a00, a10, a01) + _f1_counts(a11, a01, a10)
            )
            ys = np.concatenate([np.repeat(by_animal_y[i], int(counts[i])) for i in range(len(animals)) if counts[i]])
            ps = np.concatenate([np.tile(by_animal_p[i], int(counts[i])) for i in range(len(animals)) if counts[i]])
            auc_rep[b] = auc_mann_whitney(ys, ps)
            animal_f1_rep[b] = macro_f1(y_animal[drawn], animal_pred[drawn])
            animal_auc_rep[b] = auc_mann_whitney(y_animal[drawn], scores[drawn])
        boot_image_acc[code] = acc_rep
        boot_image_f1[code] = f1_rep
        boot_image_auc[code] = auc_rep
        boot_animal_acc[code] = animal_acc_rep
        boot_animal_f1[code] = animal_f1_rep
        acc_lo, acc_hi = percentile_interval(acc_rep)
        f1_lo, f1_hi = percentile_interval(f1_rep)
        auc_lo, auc_hi = percentile_interval(auc_rep[np.isfinite(auc_rep)])
        pa_lo, pa_hi = percentile_interval(animal_acc_rep)
        pf_lo, pf_hi = percentile_interval(animal_f1_rep)
        recall_dog = n00.sum() / (n00.sum() + n01.sum())
        recall_cat = n11.sum() / (n11.sum() + n10.sum())
        table6.append(
            {
                "model": code,
                "accuracy": (n00.sum() + n11.sum()) / (n00.sum() + n01.sum() + n10.sum() + n11.sum()),
                "accuracy_ci_low": acc_lo,
                "accuracy_ci_high": acc_hi,
                "balanced_accuracy": 0.5 * (recall_dog + recall_cat),
                "macro_f1": macro_f1(y_img, pred),
                "macro_f1_ci_low": f1_lo,
                "macro_f1_ci_high": f1_hi,
                "roc_auc": auc_mann_whitney(y_img, p_img),
                "roc_auc_ci_low": auc_lo,
                "roc_auc_ci_high": auc_hi,
                "patient_accuracy": float(np.mean(animal_pred == y_animal)),
                "patient_accuracy_ci_low": pa_lo,
                "patient_accuracy_ci_high": pa_hi,
            }
        )
        table9.append(
            {
                "model": code,
                "patients_correct": int(np.sum(animal_pred == y_animal)),
                "n_patients": len(animals),
                "accuracy": float(np.mean(animal_pred == y_animal)),
                "accuracy_ci_low": pa_lo,
                "accuracy_ci_high": pa_hi,
                "macro_f1": macro_f1(y_animal, animal_pred),
                "macro_f1_ci_low": pf_lo,
                "macro_f1_ci_high": pf_hi,
                "roc_auc": auc_mann_whitney(y_animal, scores),
                "roc_auc_ci_low": percentile_interval(animal_auc_rep[np.isfinite(animal_auc_rep)])[0],
                "roc_auc_ci_high": percentile_interval(animal_auc_rep[np.isfinite(animal_auc_rep)])[1],
            }
        )
    write_csv(SUB / "tables" / "table6_test_metrics.csv", _fmt(table6))
    paired = []
    for code in FIXED_CONFIGS:
        if code == "M0":
            continue
        for metric, store in (
            ("accuracy", boot_image_acc),
            ("macro_f1", boot_image_f1),
            ("roc_auc", boot_image_auc),
            ("patient_accuracy", boot_animal_acc),
            ("patient_macro_f1", boot_animal_f1),
        ):
            diff = store[code] - store["M0"]
            low, high = percentile_interval(diff[np.isfinite(diff)])
            if metric in {"accuracy", "macro_f1", "roc_auc"}:
                point = _point(table6, code, metric) - _point(table6, "M0", metric)
            elif metric == "patient_accuracy":
                point = _point(table9, code, "accuracy") - _point(table9, "M0", "accuracy")
            else:
                point = _point(table9, code, "macro_f1") - _point(table9, "M0", "macro_f1")
            paired.append(
                {
                    "model": code,
                    "metric": metric,
                    "difference": point,
                    "ci_low": low,
                    "ci_high": high,
                    "excludes_zero": int(low > 0.0 or high < 0.0),
                }
            )
    write_csv(SUB / "tables" / "table9_patient_metrics.csv", _fmt(table9))
    write_csv(SUB / "tables" / "table9_paired_vs_m0.csv", _fmt(paired))

    cells = {row["model"]: row for row in table6}
    geometry = []
    for model, geometry_name, rrc in (
        ("M0", "center_crop", "rrc"),
        ("M9", "center_crop", "no_rrc"),
        ("M10", "full_image", "rrc"),
        ("M7", "full_image", "no_rrc"),
    ):
        geometry.append(
            {
                "model": model,
                "evaluation_geometry": geometry_name,
                "training_crop": rrc,
                "roc_auc": cells[model]["roc_auc"],
                "macro_f1": cells[model]["macro_f1"],
            }
        )
    write_csv(SUB / "tables" / "table8_geometry.csv", _fmt(geometry))
    contrasts = []
    for name, left, right in (
        ("remove_rrc_given_center_crop", "M9", "M0"),
        ("full_image_given_rrc", "M10", "M0"),
        ("both_changes", "M7", "M0"),
        ("full_image_given_no_rrc", "M7", "M9"),
        ("remove_rrc_given_full_image", "M7", "M10"),
    ):
        contrasts.append(
            {
                "contrast": name,
                "left": left,
                "right": right,
                "roc_auc_difference": float(cells[left]["roc_auc"]) - float(cells[right]["roc_auc"]),
                "macro_f1_difference": float(cells[left]["macro_f1"]) - float(cells[right]["macro_f1"]),
            }
        )
    write_csv(SUB / "tables" / "table_s1_geometry_contrasts.csv", _fmt(contrasts))


def _f1_counts(tp: float, fp: float, fn: float) -> float:
    precision = 0.0 if tp + fp == 0.0 else tp / (tp + fp)
    recall = 0.0 if tp + fn == 0.0 else tp / (tp + fn)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _point(rows: list[dict], model: str, metric: str) -> float:
    for row in rows:
        if row["model"] == model:
            return float(row[metric])
    raise KeyError(model)


def _fmt(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        item = {}
        for key, value in row.items():
            if isinstance(value, float):
                item[key] = f"{value:.12g}"
            else:
                item[key] = value
        out.append(item)
    return out


def _score_cv(
    animals: list[str],
    y: np.ndarray,
    scores: dict[str, dict[int, np.ndarray]],
    image_pred: dict[str, dict[int, np.ndarray]],
    image_y: dict[int, np.ndarray],
    image_owner: dict[int, np.ndarray],
    image_region: dict[int, np.ndarray],
    draws: np.ndarray,
) -> tuple[list[dict], list[dict], list[dict]]:
    single = (y[draws].sum(axis=1) == 0) | (y[draws].sum(axis=1) == len(animals))
    boot_acc = {}
    boot_auc = {}
    means = []
    for code in CV_CONFIGS:
        acc_reps = []
        auc_reps = []
        acc_point = []
        auc_point = []
        for rep in REPS:
            called = ((scores[code][rep] >= 0.5) == (y == 1)).astype(float)
            acc_point.append(float(called.mean()))
            auc_point.append(auc_mann_whitney(y, scores[code][rep]))
            acc_reps.append(called[draws].mean(axis=1))
            auc_one = np.full(N_BOOT, np.nan)
            for b, drawn in enumerate(draws):
                if single[b]:
                    continue
                auc_one[b] = auc_mann_whitney(y[drawn], scores[code][rep][drawn])
            auc_reps.append(auc_one)
        boot_acc[code] = np.mean(np.stack(acc_reps), axis=0)
        boot_auc[code] = np.mean(np.stack(auc_reps), axis=0)
        means.append(
            {
                "model": code,
                "animal_accuracy": float(np.mean(acc_point)),
                "animal_auc": float(np.mean(auc_point)),
            }
        )
    comparisons = []
    raw = []
    retained = ~single
    for contrast, metric in PRIMARY:
        left, right = contrast.split("-")
        if metric == "animal_accuracy":
            replicates = boot_acc[left] - boot_acc[right]
            estimate = next(row["animal_accuracy"] for row in means if row["model"] == left) - next(
                row["animal_accuracy"] for row in means if row["model"] == right
            )
        else:
            replicates = boot_auc[left][retained] - boot_auc[right][retained]
            estimate = next(row["animal_auc"] for row in means if row["model"] == left) - next(
                row["animal_auc"] for row in means if row["model"] == right
            )
        low, high = percentile_interval(replicates)
        p_value = two_sided_tail_p(replicates)
        raw.append(p_value)
        comparisons.append(
            {
                "contrast": contrast,
                "metric": metric,
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "p_raw": p_value,
            }
        )
    for row, p_holm in zip(comparisons, holm_adjust(raw)):
        row["p_holm"] = p_holm
        if row["metric"] == "animal_accuracy":
            row["inside_pm_0.05"] = int(row["ci_low"] >= -ACC_MARGIN and row["ci_high"] <= ACC_MARGIN)
        else:
            row["inside_pm_0.05"] = ""

    regions = ("limbs", "thoracic_trunk", "caudal_trunk", "skull", "unspecified")
    region_rows = []
    for region in regions:
        mask0 = image_region[0] == region
        dog = int(np.sum(image_y[0][mask0] == 0))
        cat = int(np.sum(image_y[0][mask0] == 1))
        for code in CV_CONFIGS:
            correct = []
            total = []
            for rep in REPS:
                mask = image_region[rep] == region
                correct.append(int(np.sum(image_pred[code][rep][mask] == image_y[rep][mask])))
                total.append(int(np.sum(mask)))
            numerator = np.zeros(len(animals))
            denominator = np.zeros(len(animals))
            for rep in REPS:
                mask = image_region[rep] == region
                numerator += np.bincount(
                    image_owner[rep][mask],
                    weights=(image_pred[code][rep][mask] == image_y[rep][mask]),
                    minlength=len(animals),
                )
                denominator += np.bincount(image_owner[rep][mask], minlength=len(animals))
            point = float(sum(correct) / sum(total))
            boot = np.empty(N_BOOT)
            for b, drawn in enumerate(draws):
                counts = np.bincount(drawn, minlength=len(animals))
                den = float(counts @ (denominator / len(REPS)))
                if den == 0.0:
                    boot[b] = np.nan
                else:
                    boot[b] = float(counts @ (numerator / len(REPS))) / den
            used = boot[np.isfinite(boot)]
            low, high = percentile_interval(used)
            region_rows.append(
                {
                    "region": region,
                    "dog_images": dog,
                    "cat_images": cat,
                    "model": code,
                    "accuracy": point,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return means, comparisons, region_rows


def cv_and_region() -> None:
    rows = read_csv(SUB / "predictions" / "cv_m0_m2.csv")
    meta = {(row["patient_id"], row["image_id"]): row for row in read_csv(SUB / "metadata" / "s3_image_categories.csv")}
    animals = sorted({row["patient_id"] for row in rows if row["model"] == "M0" and int(row["repetition"]) == 0})
    index = {animal: i for i, animal in enumerate(animals)}
    y_frozen = np.empty(len(animals), dtype=int)
    for row in rows:
        if row["model"] == "M0" and int(row["repetition"]) == 0:
            y_frozen[index[row["patient_id"]]] = int(row["corrected_label"])
    if EVAL_ANIMAL not in index:
        raise SystemExit(f"missing {EVAL_ANIMAL} in CV predictions")
    if int(y_frozen[index[EVAL_ANIMAL]]) != 1:
        raise SystemExit(
            f"primary label for {EVAL_ANIMAL} must be cat (1); found {y_frozen[index[EVAL_ANIMAL]]}"
        )
    draws = animal_draws(animals)
    scores = {code: {} for code in CV_CONFIGS}
    image_pred = {code: {} for code in CV_CONFIGS}
    image_y_frozen: dict[int, np.ndarray] = {}
    image_owner: dict[int, np.ndarray] = {}
    image_region: dict[int, np.ndarray] = {}
    for rep in REPS:
        order = [row for row in rows if row["model"] == "M0" and int(row["repetition"]) == rep]
        image_y_frozen[rep] = np.asarray([int(row["corrected_label"]) for row in order], dtype=int)
        image_owner[rep] = np.asarray([index[row["patient_id"]] for row in order], dtype=int)
        image_region[rep] = np.asarray(
            [meta[(row["patient_id"], row["image_id"])]["region"] for row in order]
        )
        ids = [(row["patient_id"], row["image_id"]) for row in order]
        for code in CV_CONFIGS:
            by_id = {
                (row["patient_id"], row["image_id"]): float(row["p_cat"])
                for row in rows
                if row["model"] == code and int(row["repetition"]) == rep
            }
            p_cat = np.asarray([by_id[key] for key in ids])
            image_pred.setdefault(code, {})[rep] = (p_cat >= 0.5).astype(int)
            sums: dict[int, list[float]] = {i: [] for i in range(len(animals))}
            for key, value in zip(ids, p_cat):
                sums[index[key[0]]].append(float(value))
            scores[code][rep] = np.asarray([float(np.mean(sums[i])) for i in range(len(animals))])

    means, comparisons, region_rows = _score_cv(
        animals, y_frozen, scores, image_pred, image_y_frozen, image_owner, image_region, draws
    )
    write_csv(SUB / "tables" / "cv_primary_means.csv", _fmt(means))
    write_csv(SUB / "tables" / "cv_holm.csv", _fmt(comparisons))
    write_csv(SUB / "tables" / "table_s2_region_species.csv", _fmt(region_rows))

    y_eval = y_frozen.copy()
    y_eval[index[EVAL_ANIMAL]] = 0
    image_y_eval = {
        rep: np.where(
            np.asarray([row["patient_id"] == EVAL_ANIMAL and row["image_id"] == EVAL_IMAGE for row in order]),
            0,
            image_y_frozen[rep],
        )
        for rep, order in (
            (
                rep,
                [row for row in rows if row["model"] == "M0" and int(row["repetition"]) == rep],
            )
            for rep in REPS
        )
    }
    means_s, comparisons_s, region_s = _score_cv(
        animals, y_eval, scores, image_pred, image_y_eval, image_owner, image_region, draws
    )
    write_csv(SUB / "tables" / "cv_primary_means_eval_dog.csv", _fmt(means_s))
    write_csv(SUB / "tables" / "cv_holm_eval_dog.csv", _fmt(comparisons_s))
    write_csv(SUB / "tables" / "table_s2_region_species_eval_dog.csv", _fmt(region_s))


def selected_runs_table() -> None:
    best = json.loads((SUB / "configs" / "best_lr_selection.json").read_text(encoding="utf-8"))
    rows = []
    for item in best["experiments"]:
        rows.append(
            {
                "model": item["model"],
                "selected_learning_rate": item["selected_learning_rate"],
                "selected_epoch": item["selected_epoch"],
                "training_time_minutes": item["training_time_seconds"] / 60.0,
                "validation_macro_f1": item["best_val_macro_f1"],
            }
        )
    write_csv(SUB / "tables" / "table5_selected_runs.csv", _fmt(rows))


def check() -> None:
    fixed_tables()
    cv_and_region()
    selected_runs_table()
    table6 = {row["model"]: row for row in read_csv(SUB / "tables" / "table6_test_metrics.csv")}
    m0 = table6["M0"]
    if abs(float(m0["accuracy"]) - 0.865168539326) > 1e-9:
        raise SystemExit(f"M0 accuracy drifted: {m0['accuracy']}")
    if abs(float(m0["accuracy_ci_low"]) - 0.766666666667) > 1e-9:
        raise SystemExit(f"M0 accuracy interval drifted: {m0['accuracy_ci_low']}")
    if abs(float(m0["accuracy_ci_high"]) - 0.939403066813) > 1e-9:
        raise SystemExit(f"M0 accuracy interval drifted: {m0['accuracy_ci_high']}")

    means = {row["model"]: row for row in read_csv(SUB / "tables" / "cv_primary_means.csv")}
    expected_means = {
        "M0": (0.9441441441441443, 0.9807936507936509),
        "M1": (0.9621621621621621, 0.9840079365079365),
        "M2": (0.954954954954955, 0.9867460317460317),
    }
    for code, (acc, auc) in expected_means.items():
        if abs(float(means[code]["animal_accuracy"]) - acc) > 1e-9:
            raise SystemExit(f"{code} animal accuracy drifted: {means[code]['animal_accuracy']}")
        if abs(float(means[code]["animal_auc"]) - auc) > 1e-9:
            raise SystemExit(f"{code} animal AUC drifted: {means[code]['animal_auc']}")

    holm = read_csv(SUB / "tables" / "cv_holm.csv")
    expected = {
        ("M1-M0", "animal_accuracy"): 0.0464,
        ("M2-M0", "animal_accuracy"): 0.3912,
        ("M1-M0", "animal_auc"): 0.3912,
        ("M2-M0", "animal_auc"): 0.078,
    }
    for row in holm:
        target = expected[(row["contrast"], row["metric"])]
        if abs(float(row["p_holm"]) - target) > 1e-9:
            raise SystemExit(f"Holm drift {row['contrast']} {row['metric']}: {row['p_holm']} != {target}")

    means_s = {row["model"]: row for row in read_csv(SUB / "tables" / "cv_primary_means_eval_dog.csv")}
    expected_means_s = {
        "M0": (0.9495495495495496, 0.9905660377358491),
        "M1": (0.9675675675675676, 0.9939495263115994),
        "M2": (0.9603603603603603, 0.9943873895390495),
    }
    for code, (acc, auc) in expected_means_s.items():
        if abs(float(means_s[code]["animal_accuracy"]) - acc) > 1e-9:
            raise SystemExit(f"sensitivity {code} animal accuracy drifted: {means_s[code]['animal_accuracy']}")
        if abs(float(means_s[code]["animal_auc"]) - auc) > 1e-9:
            raise SystemExit(f"sensitivity {code} animal AUC drifted: {means_s[code]['animal_auc']}")
    holm_s = read_csv(SUB / "tables" / "cv_holm_eval_dog.csv")
    expected_s = {
        ("M1-M0", "animal_accuracy"): 0.0464,
        ("M2-M0", "animal_accuracy"): 0.3264,
        ("M1-M0", "animal_auc"): 0.3152,
        ("M2-M0", "animal_auc"): 0.1956,
    }
    for row in holm_s:
        target = expected_s[(row["contrast"], row["metric"])]
        if abs(float(row["p_holm"]) - target) > 1e-9:
            raise SystemExit(
                f"sensitivity Holm drift {row['contrast']} {row['metric']}: {row['p_holm']} != {target}"
            )

    labels = read_csv(SUB / "labels" / "corrected_labels.csv")
    excluded = {row["patient_id"] for row in labels if row["excluded"] == "1"}
    if excluded != {"Catei/pt_00d90065c2cd8f8f", "Catei/pt_042c7306aecfaf12"}:
        raise SystemExit(f"excluded ids drifted: {excluded}")
    eval_rows = [
        row
        for row in labels
        if row["patient_id"] == EVAL_ANIMAL and row["image_id"] == EVAL_IMAGE
    ]
    if len(eval_rows) != 1 or eval_rows[0]["corrected_label"] != "1":
        raise SystemExit(f"frozen label for {EVAL_ANIMAL} must be cat (1)")
    override = read_csv(SUB / "labels" / "evaluation_label_override.csv")
    if (
        len(override) != 1
        or override[0]["patient_id"] != EVAL_ANIMAL
        or override[0]["y_evaluation"] != "0"
        or override[0]["y_adjudicated_at_training"] != "1"
    ):
        raise SystemExit("evaluation_label_override.csv drifted")
    print("check passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data_root", type=Path, required=True)
    prep.add_argument("--comparison_dir", type=Path, required=True)
    prep.add_argument("--cv_dir", type=Path, required=True)
    prep.add_argument("--study_dir", type=Path, required=True)
    sub.add_parser("check")
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args)
        check()
    else:
        check()


if __name__ == "__main__":
    main()
