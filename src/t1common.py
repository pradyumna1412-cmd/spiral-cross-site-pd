"""Helpers used by synthetic_shift.py (same definitions as the original Task-1 helper module), built on common.py."""
import os, json
import numpy as np
import common as pc
from config import OUT_DIR
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
CFG = {"seeds_within": [0, 1, 2, 3, 4], "n_folds": 5, "bootstrap_n": 2000, "bootstrap_seed": 0, "masks": {"lum_dark": 150, "draw_only_blu_gt": 25, "templ_abs_blu_le": 15}}
def sp_clean_rows():
    """(dataset, path, label, subject) for HandPD + NewHandPD IDs with no image identical to a HandPD image (488 rows, 122 groups), file order."""
    h = {r["sha256"] for r in pc.ROWS if r["dataset"] == "HandPD"}
    nh = [r for r in pc.ROWS if r["dataset"] == "NewHandPD"]
    new_ids = {i for i in {r["parsed_id"] for r in nh} if not any(x["sha256"] in h for x in nh if x["parsed_id"] == i)}
    return [(r["dataset"], r["path"], r["label"], r["parsed_id"]) for r in pc.ROWS if r["dataset"] == "HandPD" or (r["dataset"] == "NewHandPD" and r["parsed_id"] in new_ids)]
def parkd_rows(): return [(r["dataset"], r["path"], r["label"], r["parsed_id"]) for r in pc.S("ParkD")]
def masks(arr):
    r, g, b = arr[..., 0].astype(float), arr[..., 1].astype(float), arr[..., 2].astype(float)
    lum = 0.299 * r + 0.587 * g + 0.114 * b; blu = b - (r + g) / 2; return lum, blu, lum < 150
def featurize_images(imgs): return pc.embed(imgs)
def subject_folds(y, g, seed, k=5):
    subs = np.array(sorted(set(g))); sy = np.array([y[g == s][0] for s in subs])
    return [(np.where(np.isin(g, subs[tr]))[0], np.where(np.isin(g, subs[te]))[0]) for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(subs, sy)]
def metrics(y, p, thr=0.5):
    y = np.asarray(y); yhat = (np.asarray(p) >= thr).astype(int)
    return {"bacc": float(balanced_accuracy_score(y, yhat)), "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
            "sens": float(yhat[y == 1].mean()) if (y == 1).any() else float("nan"), "spec": float(1 - yhat[y == 0].mean()) if (y == 0).any() else float("nan"), "ece": pc.ece(y, p)}
def subject_bootstrap(y, p, g, n=2000, seed=0, thr=0.5, fn=None):
    fn = fn or (lambda yy, pp: metrics(yy, pp, thr)); rng = np.random.default_rng(seed); subs = np.array(sorted(set(g)))
    idx_by = {s: np.where(g == s)[0] for s in subs}; sy = np.array([y[idx_by[s][0]] for s in subs]); S0, S1 = subs[sy == 0], subs[sy == 1]; vals = []
    for _ in range(n):
        pick = np.r_[rng.choice(S0, len(S0)), rng.choice(S1, len(S1))]; ii = np.concatenate([idx_by[s] for s in pick]); vals.append(fn(y[ii], p[ii]))
    return {k: [float(np.nanpercentile([v[k] for v in vals], 2.5)), float(np.nanpercentile([v[k] for v in vals], 97.5))] for k in vals[0]}
def seed_mean_and_halfwidth(a):
    """mean over seeds and 1.96*SD/sqrt(n) across seed means (seed variability; NOT a sampling CI)."""
    a = np.asarray(a, float); return float(a.mean()), float(1.96 * a.std(ddof=1) / np.sqrt(len(a)))
