#!/usr/bin/env python3
"""Post hoc analyses added in revision, from the released anonymized files only.

Run from the repository root: python revision_analyses.py
1. Primary CV re-scored without the 28 animals of the fixed-split validation
   subset, which was used to select the learning rates.
2. Region + projection baseline on the CV folds.
3. Label screening: animals whose predicted species disagrees with the folder.
"""
import collections, csv, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
SUB = ROOT / "submission"
MODELS, REPS, N_BOOT = ("M0", "M1", "M2"), ("0", "1", "2"), 5000
read = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))

labels = read(SUB / "labels/corrected_labels.csv")
info = {r["patient_id"]: r for r in labels if r["corrected_label"] != ""}
ids = sorted(info)
y = np.array([int(info[i]["corrected_label"]) for i in ids])
folder = np.array([int(info[i]["folder_label"]) for i in ids])
# 12 corrected before the analysis + 1 identified as a dog later from the hospital records
fixed_err = np.array([info[i]["corrected"] == "1" or i == "Pisici/pt_fbfe5e92c1b110ea" for i in ids])
in_val = np.array([info[i]["subset"] == "val" for i in ids])
acc_scores = collections.defaultdict(list)
for r in read(SUB / "predictions/cv_m0_m2.csv"):
    acc_scores[r["model"], r["repetition"], r["patient_id"]].append(float(r["p_cat"]))
S = {(m, k): np.array([np.mean(acc_scores[m, k, i]) for i in ids]) for m in MODELS for k in REPS}
ci = lambda v: tuple(round(float(x), 4) for x in np.percentile(v, [2.5, 97.5]))
out = []

print("1. Learning-rate selection sensitivity")
for name, idx in (("all animals", np.arange(len(ids))), ("without the 28 validation animals", np.where(~in_val)[0])):
    n = len(idx)
    draws = np.random.default_rng(42).integers(0, n, (N_BOOT, n))
    c = {m: sum(((S[m, k] >= 0.5) == y).astype(int) for k in REPS)[idx] for m in MODELS}
    for m in MODELS:
        row = [name, n, m, round(c[m].sum() / (3 * n), 4), ci(c[m][draws].sum(1) / (3 * n))]
        if m != "M0":
            d = c[m] - c["M0"]
            row += [round(d.sum() / (3 * n), 4), ci(d[draws].sum(1) / (3 * n))]
        print("  ", *row)

print("2. Region + projection baseline")
cats = collections.defaultdict(list)
for r in read(SUB / "metadata/s3_image_categories.csv"):
    cats[r["patient_id"]].append(("r:" + r["region"], "p:" + r["projection"]))
levels = sorted({v for rows in cats.values() for pair in rows for v in pair})
X = lambda p: np.array([[float(l in pair) for l in levels] for pair in cats[p]])
base = []
for k in REPS:
    spec = json.loads((ROOT / f"cv_primary_splits/folds_rep{k}.json").read_text())
    score = {}
    for f in spec["folds"]:
        tr = f["internal_train"] + f["internal_val"]
        Xt = np.vstack([X(p) for p in tr])
        yt = np.concatenate([[int(info[p]["corrected_label"])] * len(cats[p]) for p in tr])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xt, yt)
        score.update({p: clf.predict_proba(X(p))[:, 1].mean() for p in f["held_out"]})
    base.append(np.array([score[i] for i in ids]))
draws = np.random.default_rng(42).integers(0, len(ids), (N_BOOT, len(ids)))
boot = [np.mean([roc_auc_score(y[d], s[d]) for s in base]) for d in draws if 0 < y[d].sum() < len(ids)]
print("   ROC-AUC", round(np.mean([roc_auc_score(y, s) for s in base]), 4), ci(boot),
      "accuracy", round(np.mean([((s >= 0.5) == y).mean() for s in base]), 4))

print("3. Label screening (models trained on corrected labels)")
for m in MODELS:
    for k in REPS:
        flag = (S[m, k] >= 0.5) != folder
        print("  ", m, "rep", k, "mislabeled flagged", int((flag & fixed_err).sum()), "/ 13;",
              "other animals flagged", int((flag & ~fixed_err).sum()), "/", int((~fixed_err).sum()))
