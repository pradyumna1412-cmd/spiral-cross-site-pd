"""P8 synthetic-shift H1 reanalysis (descriptive; points are not independent).  Output: results/P8_h1_reanalysis.json
Reads OUT_DIR/task1/ (run synthetic_shift.py first)."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from joblib import Parallel, delayed
import common as pc, util
LAB = "descriptive; points are not independent"
from config import OUT_DIR
T1 = os.path.join(OUT_DIR, "task1"); T0 = time.time()
J = json.load(open(os.path.join(T1, "01_dose_response.json"))); Z = np.load(os.path.join(T1, "01_oof.npz"))
LADDERS = list(Z["ladders"]); ACQ = LADDERS[:6]; y, g = Z["y"], Z["g"]
OUT = {"spec": "PREREG.md P8", "label": LAB}
# (a) within-ladder rho, (b) sign count
wl = {}
for lad in LADDERS:
    pts = J["points"][lad]; s = [p["sep_bacc"] for p in pts]; d = [p["delta_bacc_seed0"] for p in pts]
    r = spearmanr(s, d).correlation; wl[lad] = {"rho": None if not np.isfinite(r) else float(r), "n_points": len(pts), "sep": s, "delta_bacc_seed0": d,
                                                 "role": "H1 acquisition ladder" if lad in ACQ else "negative control (not in the 42)"}
OUT["a_within_ladder"] = wl
rs = [wl[l]["rho"] for l in ACQ]
OUT["b_sign_count_6_ladders"] = {"negative": sum(r is not None and r < 0 for r in rs), "positive": sum(r is not None and r > 0 for r in rs), "zero_or_undefined": sum(r is None or r == 0 for r in rs)}
pts42 = [(LADDERS.index(l), lv) for l in ACQ for lv in range(7)]
def bacc(yy, pp): yh = pp >= .5; return 0.5 * (yh[yy == 1].mean() + 1 - yh[yy == 0].mean())
sep42 = np.array([J["points"][LADDERS[l]][lv]["sep_bacc"] for l, lv in pts42]); d42 = np.array([J["points"][LADDERS[l]][lv]["delta_bacc_seed0"] for l, lv in pts42])
OUT["pooled_rho_42_point_estimate"] = {"rho_sep_vs_delta_bacc": float(spearmanr(sep42, d42).correlation),
                                       "locked_rho_sep_vs_bacc": J["hypotheses"]["H1"]["rho_spearman_sep_vs_bacc_42pts"], "note": "delta = bacc - bacc(a=0), a=0 bacc is common to all ladders, so the two rhos coincide"}
# (c1) fixed-OOF bootstrap (stored OOF), 2000 draws
P, SEP = Z["P"], Z["SEP_P"]; n = len(y); subs = np.array(sorted(set(g))); suby = np.array([y[g == s][0] for s in subs]); ib = {s: np.where(g == s)[0] for s in subs}
sy = np.r_[np.zeros(n), np.ones(n)].astype(int); rng = np.random.default_rng(0); bf = []
for b in range(2000):
    pick = np.r_[rng.choice(subs[suby == 0], (suby == 0).sum()), rng.choice(subs[suby == 1], (suby == 1).sum())]
    ii = np.concatenate([ib[s] for s in pick]); jj = np.r_[ii, ii + n]
    sp = [bacc(sy[jj], SEP[l, lv, jj]) for l, lv in pts42]; ac = [bacc(y[ii], P[l, lv, 0, ii]) - bacc(y[ii], P[l, 0, 0, ii]) for l, lv in pts42]
    bf.append(spearmanr(sp, ac).correlation)
bf = np.array(bf, float)
OUT["c1_fixed_OOF_bootstrap"] = {"n_draws": 2000, "CI95": [float(np.nanpercentile(bf, 2.5)), float(np.nanpercentile(bf, 97.5))], "label": LAB + "; stored OOF scores, no refit"}
pc.save_json("P8_h1_reanalysis.json", OUT); print(OUT["b_sign_count_6_ladders"], {l: wl[l]["rho"] for l in LADDERS}, OUT["c1_fixed_OOF_bootstrap"], flush=True)
# (c2) refit bootstrap
C = os.path.join(T1, "cache"); X0 = np.load(os.path.join(C, "t1_orig_0.npy"))
FX = {(l, lv): (X0 if lv == 0 else np.load(os.path.join(C, f"t1_{LADDERS[l]}_{lv}.npy"))) for l, lv in pts42}
def draw(b):
    import warnings; from sklearn.exceptions import ConvergenceWarning
    cw = 0
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always", ConvergenceWarning)
        r = np.random.default_rng(10_000 + b)
        pick = np.r_[r.choice(subs[suby == 0], (suby == 0).sum()), r.choice(subs[suby == 1], (suby == 1).sum())]
        ii = np.concatenate([ib[s] for s in pick]); yy, gg = y[ii], g[ii]
        us = np.array(sorted(set(gg))); uy = np.array([yy[gg == s][0] for s in us]); Pp = {k: np.zeros(len(ii)) for k in FX}
        for tr_, te_ in StratifiedKFold(5, shuffle=True, random_state=0).split(us, uy):
            tr = np.where(np.isin(gg, us[tr_]))[0]; te = np.where(np.isin(gg, us[te_]))[0]; f = pc.fit(X0[ii][tr], yy[tr])
            for k, X in FX.items(): Pp[k][te] = f(X[ii][te])
        sp, ac, done = [], [], {}
        for (l, lv) in pts42:
            key = "a0" if lv == 0 else (l, lv)
            if key not in done:
                Xs = np.vstack([X0[ii], FX[(l, lv)][ii]]); s2 = np.r_[np.zeros(len(ii)), np.ones(len(ii))].astype(int); g2 = np.r_[gg, gg]; o = np.zeros(len(s2))
                for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(Xs, s2, g2): o[te] = pc.fit(Xs[tr], s2[tr])(Xs[te])
                done[key] = bacc(s2, o)
            sp.append(done[key]); ac.append(bacc(yy, Pp[(l, lv)]) - bacc(yy, Pp[(l, 0)]))
        cw = sum(issubclass(w.category, ConvergenceWarning) for w in W)
    return float(spearmanr(sp, ac).correlation), cw
NJ = int(os.environ.get("P8_JOBS", "3"))
t = time.time(); first = Parallel(n_jobs=NJ)(delayed(draw)(b) for b in range(NJ)); per_draw = (time.time() - t) / NJ
proj2000 = per_draw * 2000 / 3600; ND = 2000 if proj2000 <= 12 else 200
util.timing("P8_projection", per_draw, seconds_per_draw_effective=per_draw, n_jobs=NJ, projected_hours_2000=proj2000, chosen_draws=ND)
print("per draw (effective)", per_draw, "projected h for 2000:", proj2000, "-> draws", ND, flush=True)
rest = Parallel(n_jobs=NJ, verbose=5)(delayed(draw)(b) for b in range(NJ, ND)); allr = first + rest
rr = np.array([a for a, _ in allr], float); pc.CW[0] += sum(c for _, c in allr)
OUT["c2_refit_bootstrap"] = {"n_draws": ND, "CI95": [float(np.nanpercentile(rr, 2.5)), float(np.nanpercentile(rr, 97.5))], "median": float(np.nanmedian(rr)),
                             "projected_hours_for_2000": proj2000, "draw_rule": "2000 if projected <= 12 h, else 200 (stated)",
                             "label": LAB + "; each draw resamples SP_clean clusters and refits classifier OOF (seed 0) and every separability",
                             "refit_convergence_warnings": int(sum(c for _, c in allr))}
cw = pc.save_json("P8_h1_reanalysis.json", OUT); util.timing("P8", time.time() - T0); print(OUT["c2_refit_bootstrap"], "CW", cw)
