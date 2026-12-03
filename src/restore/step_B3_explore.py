"""EXPLORATORY (added after Step B ran; see PREREG.md addendum to Step B): selection check for B3."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score
import rc
rr = rc.S("SP_clean"); y, c = rc.y_of(rr), rc.c_of(rr); R1 = []
for r in rr:
    a = np.asarray(rc.load(r)).astype(int); lum, blu = rc.lum_blu(a); dark = lum < 150; ink = dark & (blu > 25); tm = dark & (np.abs(blu) <= 15)
    R1.append(float((tm & ndimage.binary_dilation(ink, structure=np.ones((5, 5), bool))).sum() / max(tm.sum(), 1)))
R1 = np.array(R1); cl = sorted(set(c)); clr = {k: R1[c == k].mean() for k in cl}; cly = {k: y[c == k][0] for k in cl}
def third(low):
    keep = []
    for lab in (0, 1):
        ks = sorted([k for k in cl if cly[k] == lab], key=lambda k: clr[k], reverse=not low); keep += ks[:math.ceil(len(ks) / 3)]
    return [i for i, k in enumerate(c) if k in set(keep)]
X = rc.feats(rr, "templ", lambda r: rc.render(rc.load(r), "templ", 15)); OUT = {"label": "EXPLORATORY, not pre-registered"}
for nm, low in (("lowest_third", True), ("highest_third", False)):
    idx = third(low); sub = [rr[i] for i in idx]; w, _ = rc.within(X[idx], sub)
    OUT[nm] = {"n": rc.desc(sub), "template_only": w, "R1_auc_within_subset": float(roc_auc_score(y[idx], R1[idx])),
               "R1_mean_PD": float(R1[idx][y[idx] == 1].mean()), "R1_mean_HC": float(R1[idx][y[idx] == 0].mean())}
    print(nm, round(w["mean_bacc"], 3), w["seed0_oof_CI"]["bacc"], "R1 AUC", round(OUT[nm]["R1_auc_within_subset"], 3))
OUT["R1_auc_all"] = float(roc_auc_score(y, R1)); print("R1 AUC all", round(OUT["R1_auc_all"], 3))
rc.save_json("step_B3_exploratory.json", OUT)
