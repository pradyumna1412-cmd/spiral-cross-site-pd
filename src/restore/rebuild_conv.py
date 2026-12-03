"""Clean rebuild, converged run: LogisticRegression(max_iter=100000, tol=1e-8, solver="lbfgs"), ConvergenceWarnings counted.
Writes OUT_DIR/restore/rebuild.json. Paths come from ../config.py: rows from OUT_DIR/clusters.csv (written by ../gate.py), images from DATA_DIR,
ResNet-18 features cached in CACHE_DIR/restore/feat_<variant>.npz (computed and saved when missing; the original run reused an existing cache).
Source of the Table 5 intervals (separability/clean) and the ParkD code-removal ranges (parkd). Run from src/:  python restore/rebuild_conv.py
Original description follows (its solver line is superseded).

Frozen torchvision ResNet-18 (IMAGENET1K_V1) penultimate 512-d, PIL resize 224x224, ImageNet normalisation,
StandardScaler + LogisticRegression(max_iter=2000, class_weight='balanced').

AS-PAPER arm: original files (HandPD 368, NewHandPD 264, ParkD data/spiral 102), CV folds grouped by filename ID
              (as in the earlier reproduction).
CLEAN arm:    one row per unique SHA-256 (from results/clusters.csv), CV folds grouped by identity cluster.
Bootstraps in BOTH arms resample identity clusters (gate rule), stratified by class, 2000 draws, seed 0.
"""
import os, sys, csv, json, time, collections
import numpy as np
from PIL import Image
import torch, torchvision
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src/, for config.py
from config import DATA_DIR, OUT_DIR, CACHE_DIR
RES = os.path.join(OUT_DIR, "restore"); CACHE = os.path.join(CACHE_DIR, "restore")
for _d in (RES, CACHE): os.makedirs(_d, exist_ok=True)
import warnings
from sklearn.exceptions import ConvergenceWarning
SOLVER = {"solver": "lbfgs", "max_iter": 100000, "tol": 1e-8, "C": 1.0, "class_weight": "as before (balanced; None for image-level separability)"}
CW = [0]; _osw = warnings.showwarning
def _sw(m, c, *a, **k):
    if issubclass(c, ConvergenceWarning): CW[0] += 1
    else: _osw(m, c, *a, **k)
warnings.showwarning = _sw; warnings.simplefilter("always", ConvergenceWarning)
SEEDS = [0, 1, 2, 3, 4]; NB = 2000; BSEED = 0

# ------------------------------------------------------------------ rows from the gate
rows = list(csv.DictReader(open(os.path.join(OUT_DIR, "clusters.csv"))))
for r in rows: r["label"] = int(r["label"]); r["path"] = os.path.join(DATA_DIR, r["file"])

# ------------------------------------------------------------------ features (per unique hash)
dev = "cuda" if torch.cuda.is_available() else "cpu"
NET = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
NET.fc = torch.nn.Identity(); NET.eval().to(dev)
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

def render(im, variant):
    a = np.asarray(im.convert("RGB")).astype(int); r_, g_, b_ = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * r_ + 0.587 * g_ + 0.114 * b_; blu = b_ - (r_ + g_) / 2; dark = lum < 150
    out = np.full(a.shape, 255, np.uint8)
    if variant == "draw": out[dark & (blu > 25)] = 0          # drawing-only, locked mask
    elif variant == "templ": out[dark & (np.abs(blu) <= 15)] = 0   # template-only, locked mask
    return Image.fromarray(out)

def feats(variant, paths_by_hash):
    p = os.path.join(CACHE, f"feat_{variant}.npz")
    have = dict(np.load(p, allow_pickle=False)) if os.path.exists(p) else {}
    todo = [h for h in paths_by_hash if h not in have]
    for i in range(0, len(todo), 32):
        hs = todo[i:i + 32]; ims = []
        for h in hs:
            im = Image.open(paths_by_hash[h]).convert("RGB")
            if variant != "rgb": im = render(im, variant)
            ims.append(NORM(transforms.functional.to_tensor(im.resize((224, 224)))))
        with torch.no_grad():
            f = NET(torch.stack(ims).to(dev)).float().cpu().numpy()
        for h, v in zip(hs, f): have[h] = v
    if todo: np.savez(p, **have)
    return have

sp_rows = [r for r in rows if r["dataset"] in ("HandPD", "NewHandPD")]
pk_rows = [r for r in rows if r["dataset"] == "ParkD" and r["parkd_copy"] == "spiral"]   # the 102 data/spiral files
rep = {}
for r in sp_rows + pk_rows: rep.setdefault(r["sha256"], r["path"])
F = {"rgb": feats("rgb", rep)}
sp_rep = {h: p for h, p in rep.items() if h in {r["sha256"] for r in sp_rows}}
F["templ"] = feats("templ", sp_rep); F["draw"] = feats("draw", sp_rep)
print(f"features {time.time()-T0:.0f}s", flush=True)

# ------------------------------------------------------------------ set construction
H_hash = {r["sha256"] for r in rows if r["dataset"] == "HandPD"}
NH_clusters = {r["cluster_id"] for r in rows if r["dataset"] == "NewHandPD"}
def S(rr, ids="id"):
    """rr: list of rows -> dict with hash, y, groups (filename ID for 'id', cluster for 'cluster'), cluster."""
    return {"hash": [r["sha256"] for r in rr], "y": np.array([r["label"] for r in rr]),
            "g": np.array([f"{r['dataset']}:{r['parsed_id']}" if ids == "id" else r["cluster_id"] for r in rr]),
            "c": np.array([r["cluster_id"] for r in rr]), "n": len(rr)}
def uniq(rr):
    seen, out = set(), []
    for r in rr:
        if r["sha256"] not in seen: seen.add(r["sha256"]); out.append(r)
    return out
H = [r for r in rows if r["dataset"] == "HandPD"]; NH = [r for r in rows if r["dataset"] == "NewHandPD"]
SETS = {
    # as-paper (filename-ID groups)
    "HandPD": S(H), "NewHandPD": S(NH), "ParkD": S(pk_rows), "SP": S(H + NH),
    # clean (one row per hash, cluster groups)
    "HandPD_c": S(H, "cluster"),
    "NH_ddp_c": S(uniq(NH), "cluster"),
    "NH_new_c": S([r for r in uniq(NH) if r["sha256"] not in H_hash], "cluster"),
    "HandPD_unseen_c": S([r for r in H if r["cluster_id"] not in NH_clusters], "cluster"),
    "SP_clean": S(uniq(H + NH), "cluster"),
    "ParkD_c": S(pk_rows, "cluster"),
}
def sub(name, mask_fn, newname):
    s = SETS[name]; m = np.array([mask_fn(i, s) for i in range(s["n"])])
    SETS[newname] = {"hash": [h for h, k in zip(s["hash"], m) if k], "y": s["y"][m], "g": s["g"][m], "c": s["c"][m], "n": int(m.sum())}
for a in ["HandPD", "NewHandPD", "SP", "ParkD", "HandPD_c", "NH_new_c", "SP_clean", "ParkD_c"]:
    sub(a, lambda i, s: s["y"][i] == 0, a + "_HC")
pk_codes = np.array([r["parsed_id"] for r in pk_rows])
for tag, drop in [("noV55HE", {"V55HE"}), ("noV03PE", {"V03PE"}), ("noBoth", {"V55HE", "V03PE"})]:
    m = ~np.isin(pk_codes, list(drop)); s = SETS["ParkD_c"]
    SETS[f"ParkD_c_{tag}"] = {"hash": [h for h, k in zip(s["hash"], m) if k], "y": s["y"][m], "g": s["g"][m], "c": s["c"][m], "n": int(m.sum())}
def X(name, variant="rgb"): return np.stack([F[variant][h] for h in SETS[name]["hash"]])
def desc(name):
    s = SETS[name]
    return {"images": s["n"], "groups": int(len(set(s["g"]))), "clusters": int(len(set(s["c"]))),
            "PD_img": int(s["y"].sum()), "HC_img": int((1 - s["y"]).sum()),
            "PD_clusters": int(len(set(s["c"][s["y"] == 1]))), "HC_clusters": int(len(set(s["c"][s["y"] == 0])))}

# ------------------------------------------------------------------ metrics
def ece(y, p, nb=10):
    b = np.linspace(0, 1, nb + 1); e = 0.0
    for i in range(nb):
        m = (p >= b[i]) & ((p < b[i + 1]) if i < nb - 1 else (p <= b[i + 1]))
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)
def met(y, p):
    yh = (p >= .5).astype(int)
    return {"bacc": float(balanced_accuracy_score(y, yh)), "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
            "sens": float(yh[y == 1].mean()) if (y == 1).any() else float("nan"),
            "spec": float(1 - yh[y == 0].mean()) if (y == 0).any() else float("nan"), "ece": ece(y, p)}
def fit(Xtr, ytr, cw="balanced", rs=None):
    sc = StandardScaler().fit(Xtr); clf = LogisticRegression(max_iter=100000, tol=1e-8, solver="lbfgs", class_weight=cw, random_state=rs).fit(sc.transform(Xtr), ytr)
    return lambda Z: clf.predict_proba(sc.transform(Z))[:, 1]
def boot(y, c, fn, strata=None, n=NB, seed=BSEED):
    """Cluster bootstrap: resample clusters with replacement within strata (default: class). fn(idx)->dict."""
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

R = {"meta": {"backbone": "torchvision resnet18 IMAGENET1K_V1, fc=Identity", "torch": torch.__version__, "torchvision": torchvision.__version__,
              "pillow": Image.__version__ if hasattr(Image, "__version__") else __import__("PIL").__version__,
              "solver": SOLVER, "seeds": SEEDS, "bootstrap": "cluster, stratified by class, 2000, seed 0", "sets": {k: desc(k) for k in SETS}}}
def ck():
    R["meta"]["convergence_warnings"] = CW[0]; json.dump(R, open(os.path.join(RES, "rebuild.json"), "w"), indent=1); print(f"  [ckpt {time.time()-T0:.0f}s]", flush=True)

# ------------------------------------------------------------------ within-site
def within(name, variant="rgb"):
    Xs, s = X(name, variant), SETS[name]; y, g, c = s["y"], s["g"], s["c"]
    per_seed, per_seed_auc_folds, oofs = [], [], []
    for sd in SEEDS:
        oof = np.zeros(len(y)); fb, fa = [], []
        for tr, te in folds(y, g, sd):
            p = fit(Xs[tr], y[tr])(Xs[te]); oof[te] = p
            fb.append(balanced_accuracy_score(y[te], p >= .5)); fa.append(roc_auc_score(y[te], p))
        per_seed.append(float(np.mean(fb))); per_seed_auc_folds.append(float(np.mean(fa))); oofs.append(oof)
    o0 = oofs[0]
    return {"set": name, "n": desc(name), "bacc_mean_of_folds_mean_seeds": float(np.mean(per_seed)), "bacc_seed_SD": float(np.std(per_seed, ddof=1)),
            "per_seed": per_seed, "seed0_oof": met(y, o0), "seed0_oof_CI": boot(y, c, lambda i: met(y[i], o0[i])),
            "auc_definitions": {"seed0_pooled_oof": met(y, o0)["auc"], "mean_of_fold_aucs_mean_seeds": float(np.mean(per_seed_auc_folds)),
                                "seed_averaged_prob_pooled": float(roc_auc_score(y, np.mean(oofs, 0)))},
            "_oof0": o0}
W = {}
for a, b in [("HandPD", "HandPD_c"), ("NewHandPD", "NH_ddp_c"), ("ParkD", "ParkD_c"), ("SP", "SP_clean")]:
    W[a] = within(a); W[b] = within(b)
# AUROC attempt: per-dataset AUCs inside the pooled as-paper SP OOF
sp = SETS["SP"]; ds_sp = np.array([h.split(":")[0] for h in sp["g"]]); o = W["SP"]["_oof0"]
W["SP"]["auc_definitions"]["seed0_pooled_oof_HandPD_part"] = float(roc_auc_score(sp["y"][ds_sp == "HandPD"], o[ds_sp == "HandPD"]))
W["SP"]["auc_definitions"]["seed0_pooled_oof_NewHandPD_part"] = float(roc_auc_score(sp["y"][ds_sp == "NewHandPD"], o[ds_sp == "NewHandPD"]))
OOF = {k: v.pop("_oof0") for k, v in W.items()}
R["within"] = W; ck()

# ------------------------------------------------------------------ transfer
def transfer(a, b):
    Xa, Xb, sa, sb = X(a), X(b), SETS[a], SETS[b]
    ps = [fit(Xa, sa["y"], rs=sd)(Xb) for sd in SEEDS]
    bs = [balanced_accuracy_score(sb["y"], p >= .5) for p in ps]; p = ps[0]; y, c = sb["y"], sb["c"]
    out = {"train": a, "test": b, "n_train": desc(a), "n_test": desc(b), "point": met(y, p), "bacc_seed_SD": float(np.std(bs, ddof=1)),
           "max_abs_prob_diff_across_seeds": float(max(np.abs(q - p).max() for q in ps))}
    if len(set(y)) > 1: out["CI"] = boot(y, c, lambda i: met(y[i], p[i]))
    return out, p
CELLS = [("H->NH", "HandPD", "NewHandPD", "HandPD_c", "NH_new_c"),
         ("H->P", "HandPD", "ParkD", "HandPD_c", "ParkD_c"),
         ("NH->H", "NewHandPD", "HandPD", "NH_ddp_c", "HandPD_unseen_c"),
         ("NH->P", "NewHandPD", "ParkD", "NH_ddp_c", "ParkD_c"),
         ("P->H", "ParkD", "HandPD", "ParkD_c", "HandPD_c"),
         ("P->NH", "ParkD", "NewHandPD", "ParkD_c", "NH_new_c"),
         ("SP->P", "SP", "ParkD", "SP_clean", "ParkD_c"),
         ("P->SP", "ParkD", "SP", "ParkD_c", "SP_clean")]
T = {}; PT = {}
for key, a, b, ca, cb in CELLS:
    T[key] = {}
    T[key]["as_paper"], PT[key + "|ap"] = transfer(a, b)
    T[key]["clean"], PT[key + "|cl"] = transfer(ca, cb)
# item f: NewHandPD -> HandPD using only NewHandPD clusters absent from HandPD (training restricted)
T["f_NH_new->H"] = {"clean": transfer("NH_new_c", "HandPD_c")[0]}
R["transfer"] = T; ck()
EXP = {"SP_clean->ParkD": (T["SP->P"]["clean"]["point"], 0.637, 0.663), "SP->ParkD": (T["SP->P"]["as_paper"]["point"], 0.627, 0.643),
       "ParkD->SP_clean": (T["P->SP"]["clean"]["point"], 0.390, 0.415)}
SAN = {k: {"bacc": round(v[0]["bacc"], 3), "auc": round(v[0]["auc"], 3), "expected_bacc": v[1], "expected_auc": v[2],
           "pass": round(v[0]["bacc"], 3) == v[1] and round(v[0]["auc"], 3) == v[2]} for k, v in EXP.items()}
R["sanity_check_vs_06_convergence_check"] = SAN; ck(); print("SANITY", SAN, flush=True)
if not all(v["pass"] for v in SAN.values()):
    open(os.path.join(RES, "SANITY_FAILED.md"), "w").write("# Sanity check failed" + chr(10) * 2 + json.dumps(SAN, indent=1)); raise SystemExit("SANITY FAILED")

# ------------------------------------------------------------------ template decomposition + paired bootstrap
TP = {}
for name in ["SP", "SP_clean"]:
    TP[name] = {v: within(name, v) for v in ("rgb", "draw", "templ")}
    o = {v: TP[name][v].pop("_oof0") for v in TP[name]}
    y, c = SETS[name]["y"], SETS[name]["c"]
    ba = lambda i, v: balanced_accuracy_score(y[i], o[v][i] >= .5)
    TP[name]["paired"] = {"point": {"full-templ": ba(slice(None), "rgb") - ba(slice(None), "templ"), "full-draw": ba(slice(None), "rgb") - ba(slice(None), "draw"),
                                    "templ-draw": ba(slice(None), "templ") - ba(slice(None), "draw")},
                          "CI": boot(y, c, lambda i: {"full-templ": ba(i, "rgb") - ba(i, "templ"), "full-draw": ba(i, "rgb") - ba(i, "draw"),
                                                      "templ-draw": ba(i, "templ") - ba(i, "draw")})}
R["template"] = TP; ck()

# ------------------------------------------------------------------ d. operating point SP -> ParkD
R["operating_point"] = {"as_paper": {k: T["SP->P"]["as_paper"][k] for k in ("point", "CI")}, "clean": {k: T["SP->P"]["clean"][k] for k in ("point", "CI")},
                        "within_SP_as_paper_seed0_oof": {"point": W["SP"]["seed0_oof"], "CI": W["SP"]["seed0_oof_CI"]},
                        "within_SP_clean_seed0_oof": {"point": W["SP_clean"]["seed0_oof"], "CI": W["SP_clean"]["seed0_oof_CI"]}}

# ------------------------------------------------------------------ e. separability
def sep(a, b):
    Xa, Xb, sa, sb = X(a), X(b), SETS[a], SETS[b]
    Z = np.vstack([Xa, Xb]); s = np.r_[np.zeros(sa["n"]), np.ones(sb["n"])].astype(int)
    acc = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Z, s):
        acc.append(((fit(Z[tr], s[tr], cw=None)(Z[te]) >= .5) == s[te]).mean())
    g = np.r_[["A|" + x for x in sa["g"]], ["B|" + x for x in sb["g"]]]
    c = np.r_[["A|" + x for x in sa["c"]], ["B|" + x for x in sb["c"]]]
    sc = []; oof = np.zeros(len(s))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(Z, s, g):
        p = fit(Z[tr], s[tr])(Z[te]); oof[te] = p; sc.append(balanced_accuracy_score(s[te], p >= .5))
    return {"a": a, "b": b, "n_a": desc(a), "n_b": desc(b),
            "image_level_seed0_noweights_accuracy": float(np.mean(acc)),
            "grouped_seed42_balanced_mean_of_folds": float(np.mean(sc)),
            "grouped_pooled_oof_bacc": float(balanced_accuracy_score(s, oof >= .5)),
            "grouped_pooled_oof_CI": boot(s, c, lambda i: {"bacc": float(balanced_accuracy_score(s[i], oof[i] >= .5))}, strata=s)["bacc"]}
SEP = {"as_paper": {}, "clean": {}}
for k, a, b in [("HandPD_vs_NewHandPD", "HandPD", "NewHandPD"), ("HandPD_HC_vs_NewHandPD_HC", "HandPD_HC", "NewHandPD_HC"),
                ("SP_vs_ParkD", "SP", "ParkD"), ("SP_HC_vs_ParkD_HC", "SP_HC", "ParkD_HC")]:
    SEP["as_paper"][k] = sep(a, b)
for k, a, b in [("HandPD_vs_NH_new", "HandPD_c", "NH_new_c"), ("HandPD_HC_vs_NH_new_HC", "HandPD_c_HC", "NH_new_c_HC"),
                ("SP_clean_vs_ParkD", "SP_clean", "ParkD_c"), ("SP_clean_HC_vs_ParkD_HC", "SP_clean_HC", "ParkD_c_HC")]:
    SEP["clean"][k] = sep(a, b)
R["separability"] = SEP; ck()

# ------------------------------------------------------------------ g. ParkD leave-one-code-out
G = {"note": "subject codes are not proven to be distinct people; V55HE (15 images) and V03PE (9) may pool several participants"}
for tag in ["noV55HE", "noV03PE", "noBoth"]:
    nm = f"ParkD_c_{tag}"; w = within(nm); w.pop("_oof0")
    G[tag] = {"within": w, "SP_clean->ParkD": transfer("SP_clean", nm)[0], "ParkD->SP_clean": transfer(nm, "SP_clean")[0]}
G["all_codes"] = {"within": W["ParkD_c"], "SP_clean->ParkD": T["SP->P"]["clean"], "ParkD->SP_clean": T["P->SP"]["clean"]}
R["parkd"] = G
R["meta"]["runtime_s"] = time.time() - T0; ck(); print("DONE")
