"""Synthetic acquisition-shift ladders on SP_clean (Task 1, converged solver): 8 ladders x 7 levels, classifier OOF on shifted held-out clusters,
separability original vs shifted, hypotheses H1-H5. Outputs in OUT_DIR/task1/ (JSON, OOF npz, feature cache t1_*.npy, figure)."""
import os, sys, json, time
import numpy as np
from PIL import Image, ImageFilter
from scipy.stats import spearmanr
from t1common import CFG, sp_clean_rows, parkd_rows, featurize_images, subject_folds, metrics, subject_bootstrap, masks
from t1common import seed_mean_and_halfwidth as seed_spread
from config import OUT_DIR
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
SOLVER = {"solver": "lbfgs", "max_iter": 100000, "tol": 1e-8, "C": 1.0, "class_weight": "balanced (classifier and separability, as before)"}
CW = [0]; _orig_sw = warnings.showwarning
def _sw(message, category, *a, **k):
    if issubclass(category, ConvergenceWarning): CW[0] += 1
    else: _orig_sw(message, category, *a, **k)
warnings.showwarning = _sw; warnings.simplefilter("always", ConvergenceWarning)
def fit_lr(Xtr, ytr, class_weight="balanced"):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=100000, tol=1e-8, solver="lbfgs", class_weight=class_weight).fit(sc.transform(Xtr), ytr)
    return lambda X: clf.predict_proba(sc.transform(X))[:, 1]
OUTD = os.path.join(OUT_DIR, "task1"); CACHE = os.path.join(OUTD, "cache")
os.makedirs(CACHE, exist_ok=True)
def save_json(name, obj):
    obj = dict(obj); obj["solver"] = SOLVER; obj["convergence_warnings"] = CW[0]
    with open(os.path.join(OUTD, name), "w") as fh: json.dump(obj, fh, indent=2, default=float)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score

T0 = time.time()
FIG = os.path.join(OUTD, "figures"); os.makedirs(FIG, exist_ok=True)
LEVELS = [i / 6 for i in range(7)]
LADDERS = ["F1_ink_neutral", "F2_resolution", "F3_blur", "F4_intensity", "F5_guide_suppress", "COMB", "NC1_brightness", "NC2_rotation"]
ACQ = LADDERS[:6]
SEEDS = CFG["seeds_within"]; NB = CFG["bootstrap_n"]; BS = CFG["bootstrap_seed"]

# ------------------------------------------------------------- data: SP_clean
rows = sp_clean_rows()
y = np.array([r[2] for r in rows]); g = np.array([f"{r[0]}:{r[3]}" for r in rows])
assert len(rows) == 488 and len(set(g)) == 122, (len(rows), len(set(g)))
print("SP_clean", len(rows), "images", len(set(g)), "clusters", flush=True)

# ParkD target acquisition statistics (never used for training/testing)
pk = parkd_rows()
lm, ls = [], []
for r in pk:
    a = np.asarray(Image.open(r[1]).convert("RGB"), np.float32)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    lm.append(lum.mean()); ls.append(lum.std())
TGT = {"lum_mean": float(np.mean(lm)), "lum_sd": float(np.mean(ls)), "long_side_px": 256}
CONF = {"levels": LEVELS, "ladders": LADDERS, "parkd_target": TGT, "F3_sigma_max_px": 3.0, "NC1_gain_max": 0.05, "NC2_deg_max": 5.0,
        "COMB_order": ["F5", "F1", "F4", "F2", "F3"], "resample": "bicubic", "data": "SP_clean (488 images, 122 clusters)",
        "classifier": "frozen ResNet-18 + StandardScaler + LR(balanced, lbfgs, tol 1e-8, max_iter 100000)", "threshold": 0.5}
save_json("01_config.json", CONF)

# ------------------------------------------------------------- shift operators
def f1(a, s):
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return (1 - s) * a + s * lum[..., None]

def f2(a, s):
    if s == 0: return a
    H, W = a.shape[:2]; L = max(H, W)
    t = np.exp((1 - s) * np.log(L) + s * np.log(TGT["long_side_px"]))
    k = t / L; im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    sm = im.resize((max(1, round(W * k)), max(1, round(H * k))), Image.BICUBIC)
    return np.asarray(sm.resize((W, H), Image.BICUBIC), np.float32)

def f3(a, s):
    if s == 0: return a
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=CONF["F3_sigma_max_px"] * s)), np.float32)

def f4(a, s):
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    mu, sd = lum.mean(), max(lum.std(), 1e-3)
    m = (1 - s) * mu + s * TGT["lum_mean"]; k = ((1 - s) * sd + s * TGT["lum_sd"]) / sd
    return (a - mu) * k + m

def f5(a, s, tmask):
    out = a.copy(); out[tmask] = (1 - s) * a[tmask] + s * 255.0
    return out

def nc1(a, s): return a * (1 + CONF["NC1_gain_max"] * s)

def nc2(a, s):
    if s == 0: return a
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return np.asarray(im.rotate(CONF["NC2_deg_max"] * s, resample=Image.BICUBIC, fillcolor=(255, 255, 255)), np.float32)

def shift(a, tmask, ladder, s):
    if ladder == "F1_ink_neutral": b = f1(a, s)
    elif ladder == "F2_resolution": b = f2(a, s)
    elif ladder == "F3_blur": b = f3(a, s)
    elif ladder == "F4_intensity": b = f4(a, s)
    elif ladder == "F5_guide_suppress": b = f5(a, s, tmask)
    elif ladder == "COMB": b = f3(f2(f4(f1(f5(a, s, tmask), s), s), s), s)
    elif ladder == "NC1_brightness": b = nc1(a, s)
    elif ladder == "NC2_rotation": b = nc2(a, s)
    return Image.fromarray(np.clip(b, 0, 255).astype(np.uint8))

# ------------------------------------------------------------- features (cached per ladder/level)
def feats(ladder, li):
    p = os.path.join(CACHE, f"t1_{ladder if li else 'orig'}_{li}.npy")
    if os.path.exists(p): return np.load(p)
    X = []
    for i in range(0, len(rows), 32):
        ims = []
        for r in rows[i:i + 32]:
            a = np.asarray(Image.open(r[1]).convert("RGB"), np.float32)
            _, blu, dark = masks(a)
            ims.append(shift(a, dark & (np.abs(blu) <= CFG["masks"]["templ_abs_blu_le"]), ladder, LEVELS[li]) if li else Image.fromarray(a.astype(np.uint8)))
        X.append(featurize_images(ims))
    X = np.concatenate(X); np.save(p, X); return X

X0 = feats("orig", 0)
F = {}
for lad in LADDERS:
    F[lad] = [X0] + [feats(lad, li) for li in range(1, 7)]
    print(f"features {lad} done {time.time()-T0:.0f}s", flush=True)
# save one example image per ladder at a=1 for the record
ex = rows[0]; a = np.asarray(Image.open(ex[1]).convert("RGB"), np.float32); _, blu, dark = masks(a)
for lad in LADDERS:
    shift(a, dark & (np.abs(blu) <= 15), lad, 1.0).save(os.path.join(FIG, f"01_example_{lad}_a1.png"))

# ------------------------------------------------------------- classifier OOF on shifted held-out clusters
P = np.zeros((len(LADDERS), 7, len(SEEDS), len(rows)))
for si, s in enumerate(SEEDS):
    for tr, te in subject_folds(y, g, s, CFG["n_folds"]):
        f = fit_lr(X0[tr], y[tr])
        for li_, lad in enumerate(LADDERS):
            for lv in range(7):
                P[li_, lv, si, te] = f(F[lad][lv][te])
print(f"classifier done {time.time()-T0:.0f}s", flush=True)

# ------------------------------------------------------------- separability original vs shifted
SEP_P = np.zeros((len(LADDERS), 7, 2 * len(rows)))
sg = np.r_[g, g]; sy = np.r_[np.zeros(len(rows)), np.ones(len(rows))].astype(int)
for li_, lad in enumerate(LADDERS):
    for lv in range(7):
        X = np.vstack([X0, F[lad][lv]])
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, sy, sg):
            SEP_P[li_, lv, te] = fit_lr(X[tr], sy[tr])(X[te])
print(f"separability done {time.time()-T0:.0f}s", flush=True)
np.savez_compressed(os.path.join(OUTD, "01_oof.npz"), P=P, SEP_P=SEP_P, y=y, g=g, ladders=np.array(LADDERS), levels=np.array(LEVELS))

def bacc(yy, pp): return balanced_accuracy_score(yy, (pp >= .5).astype(int))

# ------------------------------------------------------------- per point results
OUT = {"config": CONF, "points": {}}
for li_, lad in enumerate(LADDERS):
    OUT["points"][lad] = []
    for lv in range(7):
        m0 = metrics(y, P[li_, lv, 0])
        per_seed = [metrics(y, P[li_, lv, si]) for si in range(len(SEEDS))]
        ms, hs = seed_spread([q["bacc"] for q in per_seed])
        d_seed = [per_seed[si]["bacc"] - metrics(y, P[li_, 0, si])["bacc"] for si in range(len(SEEDS))]
        OUT["points"][lad].append({
            "a": LEVELS[lv], "sep_bacc": float(bacc(sy, SEP_P[li_, lv])),
            "seed0": m0, "seed0_ci95": subject_bootstrap(y, P[li_, lv, 0], g, NB, BS),
            "bacc_mean_seeds": ms, "bacc_seed_halfwidth_1.96SD_over_sqrt_n_not_a_CI": hs,
            "auc_mean_seeds": float(np.mean([q["auc"] for q in per_seed])),
            "sens_mean_seeds": float(np.mean([q["sens"] for q in per_seed])),
            "ece_mean_seeds": float(np.mean([q["ece"] for q in per_seed])),
            "delta_bacc_seed0": float(m0["bacc"] - metrics(y, P[li_, 0, 0])["bacc"]),
            "delta_bacc_mean_seeds": float(np.mean(d_seed))})
        z = OUT["points"][lad][-1]
        print(f"{lad:18s} a={LEVELS[lv]:.2f} sep {z['sep_bacc']:.3f}  bacc0 {m0['bacc']:.3f} CI {z['seed0_ci95']['bacc']}  mean {ms:.3f} (seed half-width {hs:.3f})  auc {m0['auc']:.3f} sens {m0['sens']:.3f} ece {m0['ece']:.3f}", flush=True)
save_json("01_dose_response.json", OUT)

# ------------------------------------------------------------- hypothesis tests with cluster bootstrap
subs = np.array(sorted(set(g))); suby = np.array([y[g == s][0] for s in subs])
idx_by = {s: np.where(g == s)[0] for s in subs}
rng = np.random.default_rng(BS)
acq_ids = [LADDERS.index(l) for l in ACQ]
pts = [(li_, lv) for li_ in acq_ids for lv in range(7)]
sep_pt = np.array([OUT["points"][LADDERS[li_]][lv]["sep_bacc"] for li_, lv in pts])
acc_pt = np.array([OUT["points"][LADDERS[li_]][lv]["seed0"]["bacc"] for li_, lv in pts])
rho = float(spearmanr(sep_pt, acc_pt).correlation)
ci_li = LADDERS.index("COMB")
boot_rho, boot_diff = [], []
n = len(rows)
for b in range(NB):
    pick = np.r_[rng.choice(subs[suby == 0], (suby == 0).sum()), rng.choice(subs[suby == 1], (suby == 1).sum())]
    ii = np.concatenate([idx_by[s] for s in pick]); jj = np.r_[ii, ii + n]
    sp = [bacc(sy[jj], SEP_P[li_, lv, jj]) for li_, lv in pts]
    ac = [bacc(y[ii], P[li_, lv, 0, ii]) for li_, lv in pts]
    r_ = spearmanr(sp, ac).correlation
    boot_rho.append(r_ if np.isfinite(r_) else np.nan)
    boot_diff.append(bacc(y[ii], P[ci_li, 6, 0, ii]) - bacc(y[ii], P[ci_li, 0, 0, ii]))
rho_ci = [float(np.nanpercentile(boot_rho, 2.5)), float(np.nanpercentile(boot_rho, 97.5))]
H1 = "supported" if (rho <= -0.5 and rho_ci[1] < 0) else ("contradicted" if rho_ci[0] > 0 else "not supported (inconclusive)")

comb = [OUT["points"]["COMB"][lv]["seed0"]["bacc"] for lv in range(7)]
drop = comb[0] - comb[6]; dci = [float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))]
mono = all(comb[i + 1] <= comb[i] + 0.02 for i in range(6))
H2 = "supported" if (drop >= 0.10 and dci[1] < 0 and mono) else "not supported"

h3 = {}
for nc in ("NC1_brightness", "NC2_rotation"):
    z = OUT["points"][nc][6]
    h3[nc] = {"sep_a1": z["sep_bacc"], "delta_bacc_a1": z["delta_bacc_seed0"], "pass": bool(z["sep_bacc"] < 0.65 and abs(z["delta_bacc_seed0"]) < 0.03)}
H3 = "supported" if all(v["pass"] for v in h3.values()) else "not supported"

h4 = {}
for lad in ACQ[:5]:
    z = OUT["points"][lad][1]
    h4[lad] = {"sep_a1/6": z["sep_bacc"], "delta_bacc_a1/6": z["delta_bacc_seed0"], "over_predicts": bool(z["sep_bacc"] >= 0.95 and abs(z["delta_bacc_seed0"]) < 0.02)}

bands = {"LOW<0.65": [], "MODERATE": [], "HIGH>=0.90": []}
for (li_, lv), sp_, in zip(pts, sep_pt):
    d = OUT["points"][LADDERS[li_]][lv]["delta_bacc_seed0"]
    bands["LOW<0.65" if sp_ < 0.65 else ("HIGH>=0.90" if sp_ >= 0.90 else "MODERATE")].append(d)
h5 = {k: {"n_points": len(v), "mean_delta_bacc": float(np.mean(v)) if v else None} for k, v in bands.items()}

OUT["hypotheses"] = {
    "H1": {"rho_spearman_sep_vs_bacc_42pts": rho, "ci95": rho_ci, "verdict": H1},
    "H2": {"comb_bacc_by_level_seed0": comb, "drop_a0_minus_a1": drop, "paired_diff_a1_minus_a0_ci95": dci, "monotone_tol0.02": mono, "verdict": H2},
    "H3": {"detail": h3, "verdict": H3}, "H4": h4, "H5": h5}
save_json("01_dose_response.json", OUT)
print(json.dumps(OUT["hypotheses"], indent=1))

# ------------------------------------------------------------- figures
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
cols = plt.cm.tab10(np.arange(len(LADDERS)))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for li_, lad in enumerate(LADDERS):
    pp = OUT["points"][lad]
    ax[0].plot(LEVELS, [q["seed0"]["bacc"] for q in pp], "o-", color=cols[li_], label=lad, ms=3)
    ax[1].plot([q["sep_bacc"] for q in pp], [q["seed0"]["bacc"] for q in pp], "o-", color=cols[li_], ms=3, alpha=.8)
ax[0].set_xlabel("severity a"); ax[0].set_ylabel("balanced accuracy (seed 0, shifted held-out)"); ax[0].legend(fontsize=7)
ax[1].set_xlabel("separability original vs shifted (bal. acc.)"); ax[1].set_ylabel("balanced accuracy")
ax[1].axvline(0.65, ls=":", c="grey"); ax[1].axvline(0.90, ls=":", c="grey")
fig.suptitle("SYNTHETIC acquisition shift on SP_clean (not a second site)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "01_dose_response.png"), dpi=150)
print(f"DONE {time.time()-T0:.0f}s")
print("CONVERGENCE_WARNINGS", CW[0])
