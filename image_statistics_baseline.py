#!/usr/bin/env python3
"""Species baseline on simple image statistics (no neural network, CPU only).

    python image_statistics_baseline.py --data_root /path/to/vet_dataset_anon

Features are saved after every 25 images, so an interrupted run can be restarted.
"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pydicom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dicom_preprocess import dicom_to_uint8

ROOT = Path(__file__).resolve().parent
DISPUTED = "Pisici/pt_fbfe5e92c1b110ea"
STATS = ["mean", "sd", "p05", "p25", "p50", "p75", "p95", "entropy", "gradient", "otsu",
         "fg_share", "box_width", "box_height", "box_share", "fg_mean"]
TAGS = ["kvp", "log_exposure"]
B = 5000


def tag(ds, name):
    try:
        v = float(getattr(ds, name))
        return v if np.isfinite(v) and v > 0 else float("nan")
    except Exception:
        return float("nan")


def features(path):
    a = cv2.resize(dicom_to_uint8(path), (288, 288), interpolation=cv2.INTER_AREA)
    x = a.astype(np.float64) / 255
    h = np.bincount(a.ravel(), minlength=256) / a.size
    gy, gx = np.gradient(x)
    t, _ = cv2.threshold(cv2.GaussianBlur(a, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = a > t
    if fg.any():
        r, c = np.nonzero(fg)
        w = (np.percentile(c, 98) - np.percentile(c, 2) + 1) / 288
        hgt = (np.percentile(r, 98) - np.percentile(r, 2) + 1) / 288
        fm = x[fg].mean()
    else:
        w = hgt = fm = 0.0
    ds = pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=["KVP", "Exposure"])
    vals = [x.mean(), x.std(), *np.percentile(x, [5, 25, 50, 75, 95]), -(h[h > 0] * np.log2(h[h > 0])).sum(),
            np.hypot(gx, gy).mean(), t / 255, fg.mean(), w, hgt, w * hgt, fm]
    return dict(zip(STATS + TAGS, [*vals, tag(ds, "KVP"), np.log(tag(ds, "Exposure"))]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "image_statistics")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    folds = [json.loads((ROOT / f"cv_primary_splits/folds_rep{k}.json").read_text(encoding="utf-8")) for k in range(3)]
    animals = folds[0]["animals"]
    images = [(p, im["image_id"]) for p in sorted(animals) for im in animals[p]["images"]]
    missing = [i for _, i in images if not (a.data_root / i).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(images)} images not found, e.g. {a.data_root / missing[0]}")

    cols, fpath = ["image_id", *STATS, *TAGS], a.out_dir / "image_features.csv"
    done = {}
    if fpath.is_file():
        with open(fpath, encoding="utf-8") as fh:
            done = {r["image_id"]: {c: float(r[c]) for c in cols[1:]} for r in csv.DictReader(fh)}

    def save():
        with open(fpath, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerows([i, *(repr(float(done[i][c])) for c in cols[1:])] for _, i in images if i in done)

    for n, (_, i) in enumerate(images, 1):
        if i not in done:
            done[i] = features(a.data_root / i)
        if n % 25 == 0 or n == len(images):
            save()
            print(f"features {n}/{len(images)}", flush=True)

    ids = sorted(animals)
    y_plan = np.array([animals[p]["y_adjudicated"] for p in ids])
    by = defaultdict(list)
    for p, i in images:
        by[p].append(i)
    share = {t: np.mean([np.isfinite(done[i][t]) for _, i in images]) for t in TAGS}
    print("tags present:", {t: round(float(s), 3) for t, s in share.items()})
    sets = {"A image statistics": STATS}
    if min(share.values()) > 0.5:
        sets["B image statistics + kVp + exposure"] = STATS + TAGS
    else:
        print("Tube voltage / exposure are missing in these files; model B is skipped.")

    S = {}
    for name, use in sets.items():
        X = {p: np.array([[done[i][c] for c in use] for i in by[p]]) for p in ids}
        for k, spec in enumerate(folds):
            s = {}
            for f in spec["folds"]:
                tr = f["internal_train"] + f["internal_val"]
                Xt = np.vstack([X[p] for p in tr])
                yt = np.concatenate([[animals[p]["y_adjudicated"]] * len(X[p]) for p in tr])
                med = np.nanmedian(Xt, axis=0)               # training fold only
                fill = lambda M: np.where(np.isfinite(M), M, med)
                m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
                m.fit(fill(Xt), yt)
                s.update({p: m.predict_proba(fill(X[p]))[:, 1].mean() for p in f["held_out"]})
            S[name, k] = np.array([s[p] for p in ids])
    net = defaultdict(list)
    with open(ROOT / "submission/predictions/cv_m0_m2.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            net[r["model"], int(r["repetition"]), r["patient_id"]].append(float(r["p_cat"]))
    for m in ("M0", "M2"):
        for k in range(3):
            S[m, k] = np.array([np.mean(net[m, k, p]) for p in ids])

    names = [*sets, "M0", "M2"]
    draws = np.random.default_rng(42).integers(0, len(ids), (B, len(ids)))
    ci = lambda v: [f"{q:.4f}" for q in np.percentile(v, [2.5, 97.5])]
    rows = []
    for scoring in ("planned label", "disputed animal scored as dog"):
        y = y_plan.copy()
        if scoring != "planned label":
            y[ids.index(DISPUTED)] = 0
        auc = lambda n, d: np.mean([roc_auc_score(y[d], S[n, k][d]) for k in range(3)])
        full, boot = np.arange(len(ids)), {}
        for n in names:
            boot[n] = np.array([auc(n, d) for d in draws])
            hit = np.mean([(S[n, k] >= 0.5) == (y == 1) for k in range(3)], axis=0)
            rows.append([scoring, n, "ROC-AUC", f"{auc(n, full):.4f}", *ci(boot[n])])
            rows.append([scoring, n, "accuracy", f"{hit.mean():.4f}", *ci(hit[draws].mean(1))])
        for n in ("M0", "M2"):
            for b in sets:
                rows.append([scoring, f"{n} minus {b[0]}", "ROC-AUC difference",
                             f"{auc(n, full) - auc(b, full):.4f}", *ci(boot[n] - boot[b])])
    out = a.out_dir / "image_statistics_results.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scoring", "model", "metric", "estimate", "ci_low", "ci_high"])
        w.writerows(rows)
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
