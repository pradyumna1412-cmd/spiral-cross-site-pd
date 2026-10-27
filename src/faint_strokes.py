"""Q3 ParkD faint-stroke sensitivity (descriptive with verdict line). Spec: pre-registration Amendment 3, Q3. Output: results/Q3_faint_strokes.json."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from skimage.filters import threshold_otsu
import common as pc, pp, util
T0 = time.time(); LAB = "descriptive (Amendment 3, Q3); not in the Holm family"
SP, P = pc.S("SP_clean"), pc.S("ParkD"); yP, cP = pc.y_of(P), pc.c_of(P)
per = []
for r in P:
    a = np.asarray(pc.load(r)).astype(int); lum, _ = pc.lum_blu(a); b = lum < 150; ot = threshold_otsu(lum, nbins=256)
    raw1, raw2 = lum < ot, lum < 200
    per.append({"file": r["file"], "cluster": r["cluster_id"], "label": int(r["label"]), "otsu_threshold": float(ot),
                "retained_otsu": float((b & raw1).sum() / raw1.sum()) if raw1.sum() else None, "raw_ink_px_otsu": int(raw1.sum()),
                "retained_lum200": float((b & raw2).sum() / raw2.sum()) if raw2.sum() else None, "raw_ink_px_lum200": int(raw2.sum()),
                "bin_dark_fraction": float(b.mean()), "flagged": bool(b.mean() < 0.005)})
def summ_cls(key):
    out = {}
    for lab, nm in ((0, "HC"), (1, "PD")):
        v = np.array([p[key] for p in per if p["label"] == lab and p[key] is not None], float)
        out[nm] = {"median": float(np.median(v)), "min": float(v.min()), "n": int(len(v))}
    return out
fl = np.array([p["flagged"] for p in per]); OUT = {"spec": "pre-registration Amendment 3, Q3", "label": LAB, "per_image": per,
     "retained_fraction_otsu": summ_cls("retained_otsu"), "retained_fraction_lum200": summ_cls("retained_lum200"), "bin_dark_fraction": summ_cls("bin_dark_fraction"),
     "flagged_files": [p["file"] for p in per if p["flagged"]]}
# exclusion: flagged images removed; a whole cluster removed only if all its images are flagged
keep = ~fl; clusters_all = sorted(set(cP)); clusters_kept = sorted(set(cP[keep]))
OUT["excluded"] = {"images": int(fl.sum()), "images_PD": int((fl & (yP == 1)).sum()), "images_HC": int((fl & (yP == 0)).sum()),
                   "clusters_removed_entirely": [k for k in clusters_all if k not in clusters_kept],
                   "clusters_partly_reduced": sorted({cP[i] for i in np.where(fl)[0]} & set(clusters_kept))}
print("flagged", OUT["flagged_files"], OUT["excluded"], flush=True)
Fb = lambda rr: pc.feats(rr, "bin", lambda r: pp.binr(pc.load(r))); Fd = pc.feats(SP, "draw", lambda r: pc.render(pc.load(r), "draw"))
NB = 10000
def bacc(y, p): yh = p >= .5; return 0.5 * (yh[y == 1].mean() + 1 - yh[y == 0].mean())
def bvals(y, c, fn, n=NB, seed=0):
    rng = np.random.default_rng(seed); cl = np.array(sorted(set(c))); st = np.array([y[c == k][0] for k in cl]); ib = {k: np.where(c == k)[0] for k in cl}
    out = np.empty(n)
    for b in range(n):
        pick = np.concatenate([rng.choice(cl[st == s], (st == s).sum()) for s in (0, 1)]); out[b] = fn(np.concatenate([ib[k] for k in pick]))
    return out
def t5(PP):
    y, c = pc.y_of(PP), pc.c_of(PP); XbP = Fb(PP)
    dA3, sA3 = pp.cell(Fd, SP, XbP, PP, label="A3 SP_clean draw -> ParkD bin (reduced)")
    dA2, sA2 = pp.cell(Fb(SP), SP, XbP, PP, label="A2 SP_clean bin -> ParkD bin (reduced)")
    f = lambda i: bacc(y[i], sA3[i]) - bacc(y[i], sA2[i]); v = bvals(y, c, f)
    d = {"point": float(f(np.arange(len(y)))), "CI95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "p": pp.boot_p(v), "n_draws": NB, "seed": 0}
    d["includes_0"] = bool(d["CI95"][0] <= 0 <= d["CI95"][1]); return dA2, dA3, d
if fl.any():
    PR = [r for r, k in zip(P, keep) if k]
    a2, a3, d = t5(PR); OUT["reduced_set"] = {"n_test": pc.desc(PR), "A2": a2, "A3": a3, "T5_prime_A3_minus_A2": d}
else:
    OUT["reduced_set"] = "no image flagged; the rerun equals P5 (not re-tested)"
_, _, dfull = t5(P); OUT["reference_full_set_same_code_seed0"] = {"label": "descriptive reference: the full ParkD set through the same code and seed, to separate the exclusion effect from the bootstrap seed (P9 T5 used seed 5)", "T5": dfull}
VL = "If T5's conclusion (CI includes 0) is unchanged, the faint-stroke loss does not drive the guide-region transfer result."
if isinstance(OUT["reduced_set"], dict):
    inc = OUT["reduced_set"]["T5_prime_A3_minus_A2"]["includes_0"]
    OUT["verdict_line"] = VL; OUT["verdict"] = ("T5 conclusion unchanged (CI includes 0): the faint-stroke loss does not drive the guide-region transfer result" if inc
                                               else "T5 conclusion changed (CI excludes 0) after excluding flagged images")
else:
    OUT["verdict_line"] = VL; OUT["verdict"] = "no image flagged; T5 conclusion unchanged by construction"
util.timing("Q3", time.time() - T0)
cw = pc.save_json("Q3_faint_strokes.json", OUT); print(OUT.get("reduced_set", {}) if not isinstance(OUT["reduced_set"], dict) else OUT["reduced_set"]["T5_prime_A3_minus_A2"], dfull, OUT["verdict"], "CW", cw)
