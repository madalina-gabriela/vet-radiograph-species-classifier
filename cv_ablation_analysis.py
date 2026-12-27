#!/usr/bin/env python3
"""Compare M3, M4, M5, M7 with M0 in the repeated animal-level CV.

Run from the repository root after cv_ablation.py has finished:
    python cv_ablation_analysis.py --out_dir outputs/cv_ablation
Writes cv_ablation_results.csv next to the predictions.
"""
import argparse, csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
REPS, B = (0, 1, 2), 5000
DISPUTED = "Pisici/pt_fbfe5e92c1b110ea"


def read(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def holm(p):
    order, out, run = sorted(range(len(p)), key=lambda i: p[i]), [0.0] * len(p), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        out[i] = run
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "cv_ablation")
ap.add_argument("--configs", nargs="+", default=["M3", "M4", "M5", "M7"])
args = ap.parse_args()

img = {}   # (model, rep) -> {image key: (animal, label, p_cat)}
for r in read(ROOT / "submission/predictions/cv_m0_m2.csv"):
    if r["model"] == "M0":
        img.setdefault(("M0", int(r["repetition"])), {})[r["image_id"].split("/")[-1]] = (
            r["patient_id"], int(r["corrected_label"]), float(r["p_cat"]))
for m in args.configs:
    for k in REPS:
        path = args.out_dir / f"rep{k}" / m / "predictions_images.csv"
        if not path.is_file():
            raise SystemExit(f"Missing: {path}")
        img[m, k] = {r["image_id"].split("/")[-1]: (r["animal_id"], int(r["y_adjudicated"]), float(r["p_cat"]))
                     for r in read(path)}
        ref = {i: v[:2] for i, v in img["M0", k].items()}
        if {i: v[:2] for i, v in img[m, k].items()} != ref:
            raise SystemExit(f"{m} rep {k}: images, animals or labels differ from M0")

models = ["M0"] + args.configs
animals = sorted({v[0] for v in img["M0", 0].values()})
label = {v[0]: v[1] for v in img["M0", 0].values()}
draws = np.random.default_rng(42).integers(0, len(animals), (B, len(animals)))
score = {}
for key, d in img.items():
    s = defaultdict(list)
    for a, _, p in d.values():
        s[a].append(p)
    score[key] = np.array([np.mean(s[a]) for a in animals])

rows = []
for scoring in ("planned label", "disputed animal scored as dog"):
    y = np.array([label[a] for a in animals])
    if scoring != "planned label":
        y[animals.index(DISPUTED)] = 0
    hit = {m: sum(((score[m, k] >= 0.5) == (y == 1)).astype(int) for k in REPS) for m in models}
    n = len(REPS) * len(animals)
    block = []
    for m in models:
        im_acc, im_f1 = [], []
        for k in REPS:
            yy = np.array([0 if (scoring != "planned label" and v[0] == DISPUTED) else v[1] for v in img[m, k].values()])
            pp = np.array([int(v[2] >= 0.5) for v in img[m, k].values()])
            im_acc.append((yy == pp).mean())
            im_f1.append(f1_score(yy, pp, average="macro"))
        row = {"scoring": scoring, "model": m, "animal_accuracy": hit[m].sum() / n,
               "animal_auc": np.mean([roc_auc_score(y, score[m, k]) for k in REPS]),
               "image_accuracy": np.mean(im_acc), "image_macro_f1": np.mean(im_f1),
               "diff_accuracy": "", "ci_low": "", "ci_high": "", "p_raw": "", "p_holm": ""}
        if m != "M0":
            d = hit[m] - hit["M0"]
            b = d[draws].sum(1)                      # integers: exact ties at zero
            lo, hi = np.percentile(b / n, [2.5, 97.5])
            p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
            row.update(diff_accuracy=d.sum() / n, ci_low=lo, ci_high=hi, p_raw=p)
        block.append(row)
    for row, p in zip(block[1:], holm([r["p_raw"] for r in block[1:]])):
        row["p_holm"] = p
    rows += block

out = args.out_dir / "cv_ablation_results.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
print(out.read_text())
