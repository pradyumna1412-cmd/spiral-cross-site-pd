"""Restore-stage common module. Data sets from OUT_DIR/clusters.csv (written by ../gate.py; file paths relative to DATA_DIR).
Classifier: StandardScaler + LogisticRegression(class_weight='balanced' unless stated, C=1, lbfgs, tol=1e-8, max_iter=100000).
ConvergenceWarnings are counted in CW and written into every JSON by save_json.
Features: torchvision ResNet-18 / EfficientNet-B0 (ImageNet), PIL resize to 224x224, ImageNet normalisation, penultimate layer.
Feature caches go to CACHE_DIR/restore/<backbone>_<key>.npz (keyed by image SHA-256). JSON outputs go to OUT_DIR/restore, figures to FIG_DIR.
Paths come from ../config.py (DATA_DIR, OUT_DIR, CACHE_DIR).
"""
import os, sys, csv, json, warnings
import numpy as np
from PIL import Image
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src/, for config.py
from config import DATA_DIR, OUT_DIR, CACHE_DIR, FIG_DIR as FIG
RES = os.path.join(OUT_DIR, "restore"); CACHE = os.path.join(CACHE_DIR, "restore")
for _d in (RES, CACHE): os.makedirs(_d, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]; NB = 2000; BSEED = 0
SOLVER = {"solver": "lbfgs", "C": 1.0, "tol": 1e-8, "max_iter": 100000, "class_weight": "balanced unless stated"}

CW = [0]; _osw = warnings.showwarning
def _sw(m, c, *a, **k):
    if issubclass(c, ConvergenceWarning): CW[0] += 1
    else: _osw(m, c, *a, **k)
warnings.showwarning = _sw; warnings.simplefilter("always", ConvergenceWarning)

ROWS = list(csv.DictReader(open(os.path.join(OUT_DIR, "clusters.csv"))))
for r in ROWS: r["label"] = int(r["label"]); r["path"] = os.path.join(DATA_DIR, r["file"])

def _uniq(rr):
    s, o = set(), []
    for r in rr:
        if r["sha256"] not in s: s.add(r["sha256"]); o.append(r)
    return o
H = [r for r in ROWS if r["dataset"] == "HandPD"]
NH = [r for r in ROWS if r["dataset"] == "NewHandPD"]
H_HASH = {r["sha256"] for r in H}; NH_CL = {r["cluster_id"] for r in NH}
SETS = {"HandPD": H, "NH_ddp": _uniq(NH), "NH_new": [r for r in _uniq(NH) if r["sha256"] not in H_HASH],
        "HandPD_unseen": [r for r in H if r["cluster_id"] not in NH_CL], "SP_clean": _uniq(H + NH),
        "ParkD": [r for r in ROWS if r["dataset"] == "ParkD" and r["parkd_copy"] == "spiral"]}
def S(name, hc_only=False):
    rr = SETS[name]
    if hc_only: rr = [r for r in rr if r["label"] == 0]
    return rr
def y_of(rr): return np.array([r["label"] for r in rr])
def c_of(rr): return np.array([r["cluster_id"] for r in rr])
def desc(rr):
    y, c = y_of(rr), c_of(rr)
    return {"images": len(rr), "clusters": int(len(set(c))), "PD_clusters": int(len(set(c[y == 1]))), "HC_clusters": int(len(set(c[y == 0])))}

# ------------------------------------------------------------------ image ops
def lum_blu(a):
    a = a.astype(float); lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]; blu = a[..., 2] - (a[..., 0] + a[..., 1]) / 2
    return lum, blu
def render(im, variant, t=15):
    """Locked masks. 'draw' = dark & blu>25 black on white; 'templ' = dark & |blu|<=t black on white."""
    a = np.asarray(im.convert("RGB")).astype(int); lum, blu = lum_blu(a); dark = lum < 150
    out = np.full(a.shape, 255, np.uint8)
    if variant == "draw": out[dark & (blu > 25)] = 0
    elif variant == "templ": out[dark & (np.abs(blu) <= t)] = 0
    else: raise ValueError(variant)
    return Image.fromarray(out)
def bbox_fit(im, size=224):
    """Crop to the bounding box of dark pixels, resize preserving aspect ratio into size x size with white padding."""
    g = np.asarray(im.convert("L")); ys, xs = np.where(g < 128)
    if len(xs) == 0: return Image.new("RGB", (size, size), (255, 255, 255))
    crop = im.convert("RGB").crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)); w, h = crop.size; k = size / max(w, h)
    crop = crop.resize((max(1, round(w * k)), max(1, round(h * k))), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (255, 255, 255)); canvas.paste(crop, ((size - crop.size[0]) // 2, (size - crop.size[1]) // 2)); return canvas

# ------------------------------------------------------------------ features
_NETS = {}
def _net(backbone):
    if backbone not in _NETS:
        import torch, torchvision
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if backbone == "resnet18":
            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); m.fc = torch.nn.Identity()
        elif backbone == "effb0":
            m = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1); m.classifier = torch.nn.Identity()
        else: raise ValueError(backbone)
        _NETS[backbone] = (m.eval().to(dev), dev)
    return _NETS[backbone]
def embed(ims, backbone="resnet18", bs=32):
    import torch
    from torchvision import transforms
    m, dev = _net(backbone); norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]); out = []
    with torch.no_grad():
        for i in range(0, len(ims), bs):
            t = torch.stack([norm(transforms.functional.to_tensor(im.convert("RGB").resize((224, 224)))) for im in ims[i:i + bs]]).to(dev)
            out.append(m(t).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 512))
def feats(rr, key, make, backbone="resnet18"):
    """key: cache name of the image variant; make(row)->PIL image. Returns (N,d) in row order. Cache keyed by sha256."""
    have = {}
    p = os.path.join(CACHE, f"{backbone}_{key}.npz")
    if os.path.exists(p): have.update(dict(np.load(p)))
    todo = [r for r in _uniq(rr) if r["sha256"] not in have]
    if todo:
        new = {}
        for i in range(0, len(todo), 64):
            b = todo[i:i + 64]; v = embed([make(r) for r in b], backbone)
            for r, x in zip(b, v): new[r["sha256"]] = x
        old = dict(np.load(p)) if os.path.exists(p) else {}
        old.update(new); np.savez(p, **old); have.update(new)
    return np.stack([have[r["sha256"]] for r in rr])
def load(r): return Image.open(r["path"]).convert("RGB")

# ------------------------------------------------------------------ models and metrics
def fit(Xtr, ytr, cw="balanced", sample_weight=None):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=1.0, solver="lbfgs", tol=1e-8, max_iter=100000, class_weight=cw).fit(sc.transform(Xtr), ytr, sample_weight=sample_weight)
    return lambda Z: clf.predict_proba(sc.transform(Z))[:, 1]
def ece(y, p, nb=10):
    b = np.linspace(0, 1, nb + 1); e = 0.0
    for i in range(nb):
        m = (p >= b[i]) & ((p < b[i + 1]) if i < nb - 1 else (p <= b[i + 1]))
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)
def met(y, p):
    yh = (p >= .5).astype(int)
    return {"bacc": float(balanced_accuracy_score(y, yh)), "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
            "sens": float(yh[y == 1].mean()) if (y == 1).any() else float("nan"), "spec": float(1 - yh[y == 0].mean()) if (y == 0).any() else float("nan"), "ece": ece(y, p)}
def boot(y, c, fn, strata=None, n=NB, seed=BSEED):
    rng = np.random.default_rng(seed); strata = y if strata is None else strata
    cl = np.array(sorted(set(c))); st = np.array([strata[c == k][0] for k in cl]); ib = {k: np.where(c == k)[0] for k in cl}
    vals = []
    for _ in range(n):
        pick = np.concatenate([rng.choice(cl[st == s], (st == s).sum()) for s in np.unique(st)])
        vals.append(fn(np.concatenate([ib[k] for k in pick])))
    return {k: [float(np.nanpercentile([v[k] for v in vals], 2.5)), float(np.nanpercentile([v[k] for v in vals], 97.5))] for k in vals[0]}
def folds(y, g, seed, k=5):
    gs = np.array(sorted(set(g))); gy = np.array([y[g == x][0] for x in gs])
    return [(np.where(np.isin(g, gs[a]))[0], np.where(np.isin(g, gs[b]))[0]) for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(gs, gy)]
def cv_oof(X, y, g, seed, fitter=None):
    fitter = fitter or (lambda a, b: fit(a, b)); oof = np.zeros(len(y)); fb = []
    for tr, te in folds(y, g, seed):
        p = fitter(X[tr], y[tr])(X[te]); oof[te] = p; fb.append(balanced_accuracy_score(y[te], p >= .5))
    return oof, float(np.mean(fb))
def within(X, rr, seeds=SEEDS):
    y, c = y_of(rr), c_of(rr); per, oofs = [], []
    for s in seeds:
        o, b = cv_oof(X, y, c, s); per.append(b); oofs.append(o)
    return {"n": desc(rr), "mean_bacc": float(np.mean(per)), "seed_SD": float(np.std(per, ddof=1)), "per_seed": per,
            "seed0_oof": met(y, oofs[0]), "seed0_oof_CI": boot(y, c, lambda i: met(y[i], oofs[0][i]))}, oofs
def transfer(Xa, ra, Xb, rb):
    p = fit(Xa, y_of(ra))(Xb); y, c = y_of(rb), c_of(rb)
    return {"n_train": desc(ra), "n_test": desc(rb), "point": met(y, p), "CI": boot(y, c, lambda i: met(y[i], p[i])),
            "seed_SD": "n/a (deterministic: converged L2-LR, no random component)"}, p
def paired(y, c, pa, pb, metric="bacc"):
    """Paired cluster bootstrap of metric(pa) - metric(pb) on identical rows."""
    f = (lambda yy, pp: balanced_accuracy_score(yy, pp >= .5)) if metric == "bacc" else (lambda yy, pp: roc_auc_score(yy, pp))
    pt = f(y, pa) - f(y, pb)
    return {"point": float(pt), "CI": boot(y, c, lambda i: {"d": f(y[i], pa[i]) - f(y[i], pb[i])})["d"]}
def sep(Xa, ra, Xb, rb, seeds=SEEDS):
    """Grouped (cluster) separability: StratifiedGroupKFold(5, shuffle, seed), balanced LR, balanced accuracy; mean of folds per seed."""
    Z = np.vstack([Xa, Xb]); s = np.r_[np.zeros(len(ra)), np.ones(len(rb))].astype(int)
    g = np.r_[["A|" + x for x in c_of(ra)], ["B|" + x for x in c_of(rb)]]; per = []; o0 = None
    for sd in seeds:
        oof = np.zeros(len(s)); fb = []
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(Z, s, g):
            p = fit(Z[tr], s[tr])(Z[te]); oof[te] = p; fb.append(balanced_accuracy_score(s[te], p >= .5))
        per.append(float(np.mean(fb)))
        if o0 is None: o0 = oof
    return {"n_a": desc(ra), "n_b": desc(rb), "mean": float(np.mean(per)), "seed_SD": float(np.std(per, ddof=1)), "per_seed": per,
            "seed0_pooled_oof_bacc": float(balanced_accuracy_score(s, o0 >= .5)),
            "seed0_CI": boot(s, g, lambda i: {"b": float(balanced_accuracy_score(s[i], o0[i] >= .5))}, strata=s)["b"]}
def save_json(name, obj):
    obj = dict(obj); obj["solver"] = SOLVER; obj["convergence_warnings"] = CW[0]
    with open(os.path.join(RES, name), "w") as fh: json.dump(obj, fh, indent=1, default=float)
    return CW[0]
