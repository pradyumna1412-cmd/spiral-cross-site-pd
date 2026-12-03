"""Transfer audit protocol output (converged run): LR max_iter=100000, tol=1e-8, lbfgs. Writes OUT_DIR/restore/audit_clean.json.
Audit-tool logic on the CLEAN sets (groups = identity clusters from OUT_DIR/clusters.csv, written by ../gate.py; images read from DATA_DIR).
Logic copied from ref/audit_tool.py: two-tone detector at 128 px (chromatic ink chroma>25, neutral dark chroma<=15,
each >=0.5% of pixels), separability = StratifiedGroupKFold(5, shuffle, seed 42) balanced LR on frozen ResNet-18
features (balanced accuracy, mean of folds), bands LOW<0.65 / MODERATE / HIGH>=0.90, +1 level on template mismatch.
The bands are NOT validated. Also tabulates the Task 1 negative controls from OUT_DIR/task1/01_dose_response.json.
Pairs that involve a data set with no images (Istanbul, which this release does not distribute or render) are skipped.
Run from src/:  python restore/audit_clean_conv.py
"""
import os, sys, csv, json
import numpy as np
from PIL import Image
import torch, torchvision
from torchvision import transforms
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src/, for config.py
from config import DATA_DIR, OUT_DIR, CACHE_DIR
RES = os.path.join(OUT_DIR, "restore"); os.makedirs(RES, exist_ok=True)
import warnings
from sklearn.exceptions import ConvergenceWarning
SOLVER = {"solver": "lbfgs", "max_iter": 100000, "tol": 1e-8, "C": 1.0, "class_weight": "as before"}
CW = [0]; _osw = warnings.showwarning
def _sw(m, c, *a, **k):
    if issubclass(c, ConvergenceWarning): CW[0] += 1
    else: _osw(m, c, *a, **k)
warnings.showwarning = _sw; warnings.simplefilter("always", ConvergenceWarning)

rows = list(csv.DictReader(open(os.path.join(OUT_DIR, "clusters.csv"))))
H_hash = {r["sha256"] for r in rows if r["dataset"] == "HandPD"}
def uniq(rr):
    s, o = set(), []
    for r in rr:
        if r["sha256"] not in s: s.add(r["sha256"]); o.append(r)
    return o
SETS = {"HandPD": [r for r in rows if r["dataset"] == "HandPD"],
        "NH_new": [r for r in uniq([r for r in rows if r["dataset"] == "NewHandPD"]) if r["sha256"] not in H_hash],
        "SP_clean": uniq([r for r in rows if r["dataset"] in ("HandPD", "NewHandPD")]),
        "ParkD": [r for r in rows if r["dataset"] == "ParkD" and r["parkd_copy"] == "spiral"],
        "Istanbul": [r for r in rows if r["dataset"] == "Istanbul"]}
for k in [k for k, v in SETS.items() if not v]: print(f"no images for {k}: its pairs are skipped"); del SETS[k]

dev = "cuda" if torch.cuda.is_available() else "cpu"
net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); net.fc = torch.nn.Identity(); net.eval().to(dev)
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
cache = os.path.join(CACHE_DIR, "restore", "resnet18_rgb.npz"); FE = dict(np.load(cache)) if os.path.exists(cache) else {}   # read-only

def extract(rr):
    feats, colour, inten, res, chrom_f, neut_f = [], [], [], [], [], []
    todo = [r for r in rr if r["sha256"] not in FE]
    for i in range(0, len(todo), 32):
        b = todo[i:i + 32]
        t = torch.stack([norm(transforms.functional.to_tensor(Image.open(os.path.join(DATA_DIR, r["file"])).convert("RGB").resize((224, 224)))) for r in b]).to(dev)
        with torch.no_grad(): f = net(t).float().cpu().numpy()
        for r, v in zip(b, f): FE[r["sha256"]] = v
    for r in rr:
        im = Image.open(os.path.join(DATA_DIR, r["file"])).convert("RGB"); W, Hh = im.size
        a = np.asarray(im.resize((128, 128)), np.float32)
        lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]; chroma = a.max(-1) - a.min(-1); dark = lum < 150
        chrom_f.append(float((dark & (chroma > 25)).mean())); neut_f.append(float((dark & (chroma <= 15)).mean()))
        blu = (a[..., 2] - (a[..., 0] + a[..., 1]) / 2).mean()
        colour.append([a[..., 0].mean(), a[..., 1].mean(), a[..., 2].mean(), blu, a[..., 0].std(), a[..., 1].std(), a[..., 2].std()])
        inten.append([lum.mean(), lum.std(), np.percentile(lum, 10), np.percentile(lum, 50), np.percentile(lum, 90), (lum < 128).mean()])
        res.append([float(W), float(Hh), W / max(Hh, 1), float(W * Hh)])
        feats.append(FE[r["sha256"]])
    c, n = float(np.mean(chrom_f)), float(np.mean(neut_f))
    return {"feats": np.array(feats), "colour": np.array(colour), "inten": np.array(inten), "res": np.array(res),
            "g": np.array([r["cluster_id"] for r in rr]), "chrom": c, "neut": n, "tpl": bool(c >= 0.005 and n >= 0.005)}
D = {k: extract(v) for k, v in SETS.items()}

def sep(A, B, key="feats"):
    Xz = np.vstack([A[key], B[key]]); y = np.r_[np.zeros(len(A[key])), np.ones(len(B[key]))]
    g = np.r_[["A" + x for x in A["g"]], ["B" + x for x in B["g"]]]; sc = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(Xz, y, g):
        s = StandardScaler().fit(Xz[tr]); clf = LogisticRegression(max_iter=100000, tol=1e-8, solver="lbfgs", class_weight="balanced").fit(s.transform(Xz[tr]), y[tr])
        sc.append(balanced_accuracy_score(y[te], clf.predict(s.transform(Xz[te]))))
    return float(np.mean(sc))
L = ["LOW", "MODERATE", "HIGH"]; base = lambda s: 0 if s < 0.65 else (1 if s < 0.90 else 2)
OUT = {"detector": {k: {"n": len(SETS[k]), "clusters": len(set(D[k]["g"])), "chromatic_ink_pct": 100 * D[k]["chrom"], "neutral_dark_pct": 100 * D[k]["neut"],
                        "template_present": D[k]["tpl"]} for k in D}, "pairs": {}}
for a, b in [("HandPD", "NH_new"), ("SP_clean", "ParkD"), ("HandPD", "ParkD"), ("NH_new", "ParkD"), ("Istanbul", "SP_clean"), ("Istanbul", "ParkD")]:
    if a not in D or b not in D: continue
    s = sep(D[a], D[b]); mm = D[a]["tpl"] != D[b]["tpl"]
    OUT["pairs"][f"{a}_vs_{b}"] = {"separability": s, "colour": sep(D[a], D[b], "colour"), "resolution": sep(D[a], D[b], "res"),
                                   "intensity": sep(D[a], D[b], "inten"), "base_band": L[base(s)], "template_mismatch": mm, "flag": L[min(base(s) + mm, 2)]}
    print(a, b, OUT["pairs"][f"{a}_vs_{b}"])
T1 = json.load(open(os.path.join(OUT_DIR, "task1", "01_dose_response.json")))["points"]
OUT["negative_controls_from_task1"] = {
    "source": "results/task1/01_dose_response.json (converged Task 1 rerun)",
    "rows": [{"ladder": l, "a": p["a"], "separability": p["sep_bacc"], "bacc_seed0": p["seed0"]["bacc"], "delta_bacc_seed0": p["delta_bacc_seed0"],
              "band": L[base(p["sep_bacc"])]} for l in ("NC1_brightness", "NC2_rotation") for p in T1[l] if p["a"] > 0]}
OUT["solver"] = SOLVER; OUT["convergence_warnings"] = CW[0]
json.dump(OUT, open(os.path.join(RES, "audit_clean.json"), "w"), indent=1); print("CONVERGENCE_WARNINGS", CW[0])
for k, v in OUT["detector"].items(): print(k, v)
