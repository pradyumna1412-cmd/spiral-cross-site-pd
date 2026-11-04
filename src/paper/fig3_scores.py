"""Fig 3: predicted scores at the target for the SP -> ParkD transfer (frozen ResNet-18 features, locked classifier), with the three thresholds.
Scores are recomputed from cached features and checked against P2_transfer.json before anything is drawn.
Usage: python fig3_scores.py RESULTS_DIR FEAT_RGB_NPZ OUT_DIR
RESULTS_DIR holds clusters.csv and P2_transfer.json. FEAT_RGB_NPZ is the ResNet-18 feature cache, keyed by image SHA-256."""
import csv, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

RES, NPZ, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
SKY, VERM = "#56B4E9", "#D55E00"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

# Data sets, as in common.py: SP_clean = HandPD + NewHandPD unique by SHA-256; ParkD = the "spiral" copy.
rows = list(csv.DictReader(open(os.path.join(RES, "clusters.csv"))))
for r in rows: r["label"] = int(r["label"])
def uniq(rr):
    seen, out = set(), []
    for r in rr:
        if r["sha256"] not in seen: seen.add(r["sha256"]); out.append(r)
    return out
sp = uniq([r for r in rows if r["dataset"] == "HandPD"] + [r for r in rows if r["dataset"] == "NewHandPD"])
pk = [r for r in rows if r["dataset"] == "ParkD" and r["parkd_copy"] == "spiral"]
cache = np.load(NPZ); X = lambda rr: np.stack([cache[r["sha256"]] for r in rr]); Y = lambda rr: np.array([r["label"] for r in rr])

# Locked classifier.
sc = StandardScaler().fit(X(sp))
clf = LogisticRegression(C=1.0, solver="lbfgs", tol=1e-8, max_iter=100000, class_weight="balanced").fit(sc.transform(X(sp)), Y(sp))
s = clf.predict_proba(sc.transform(X(pk)))[:, 1]; y = Y(pk)

# Check before drawing: stop if the scores do not reproduce P2.
cell = json.load(open(os.path.join(RES, "P2_transfer.json")))["cells"]["SP_clean->ParkD"]
bacc, auc = float(balanced_accuracy_score(y, s >= 0.5)), float(roc_auc_score(y, s))
print(f"bacc {bacc:.6f} (P2 {cell['point']['bacc']:.6f}); AUROC {auc:.6f} (P2 {cell['point']['auc']:.6f})")
if round(bacc, 3) != 0.637 or round(auc, 3) != 0.663 or round(cell["point"]["bacc"], 3) != 0.637 or round(cell["point"]["auc"], 3) != 0.663:
    sys.exit("STOP: scores do not reproduce bacc 0.637 and AUROC 0.663 at 3 decimals; no figure written")

# Draw.
lg = np.log10(np.clip(s, 1e-12, 1)); fig, ax = plt.subplots(figsize=(7.5, 3.0)); rng = np.random.default_rng(0)
for lab, nm, col, yy in ((0, "HC", SKY, 1), (1, "PD", VERM, 0)):
    v = lg[y == lab]; ax.scatter(v, yy + rng.uniform(-0.18, 0.18, len(v)), s=10, color=col, alpha=0.8, edgecolor="none", label=f"{nm} (n = {len(v)} images)")
for t, nm, ls in ((0.5, "threshold 0.5", "-"),
                  (cell["source_oof_threshold"]["t"], "threshold chosen on SP out-of-fold predictions", "--"),
                  (cell["oracle_threshold"]["t"], "oracle threshold chosen on ParkD (not a valid estimate)", ":")):
    ax.axvline(np.log10(t), color="k", ls=ls, lw=1, label=nm)
ax.set_yticks([0, 1]); ax.set_yticklabels(["PD", "HC"]); ax.set_xlabel("Predicted P(PD), log10 scale (unitless)"); ax.set_ylabel("True class")
ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0)); fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig3.png"), dpi=200, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "Fig3.tif"), dpi=400, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
print("ok")
