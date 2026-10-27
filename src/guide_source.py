"""Q2 source of the guide-region signal within SP_clean (descriptive with verdict lines). Spec: pre-registration Amendment 3, Q2.
Output: results/Q2_guide_source.json. Per-image features and registration results cached in CACHE_DIR/q2_*.npz."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from scipy import ndimage, fft as sfft
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from joblib import Parallel, delayed
import common as pc, pp, util
T0 = time.time(); LAB = "descriptive (Amendment 3, Q2); not in the Holm family"
rr = pc.S("SP_clean"); y, c = pc.y_of(rr), pc.c_of(rr); N = len(rr)
FEAT = ["centroid_x_frac", "centroid_y_frac", "bbox_w_frac", "bbox_h_frac", "bbox_aspect_w_over_h", "density_count_over_bbox_area",
        "orientation_deg", "width_px", "height_px", "stroke_width_2x_median_EDT"]

def masks(r):
    a = np.asarray(pc.load(r)).astype(int); lum, blu = pc.lum_blu(a); dark = lum < 150
    return dark & (np.abs(blu) <= 15), dark & (blu > 25)
def geometry(m):
    H, W = m.shape; ys, xs = np.nonzero(m); f = np.full(10, np.nan); f[7], f[8] = W, H
    if len(xs) == 0: return f
    f[0], f[1] = xs.mean() / W, ys.mean() / H
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    f[2], f[3], f[4], f[5] = bw / W, bh / H, bw / bh, len(xs) / (bw * bh)
    if len(xs) >= 2:
        C = np.cov(np.vstack([xs, ys]).astype(float)); ev, V = np.linalg.eigh(C); v = V[:, np.argmax(ev)]
        ang = np.degrees(np.arctan2(v[1], v[0]))
        while ang <= -90: ang += 180
        while ang > 90: ang -= 180
        f[6] = ang
    f[9] = 2 * np.median(ndimage.distance_transform_edt(m)[m])
    return f
def r512(m): return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((512, 512), Image.NEAREST)) > 127

CP = os.path.join(pc.CACHE, "q2_masks_geometry.npz")
if os.path.exists(CP):
    z = np.load(CP); G, T512, D512 = z["G"], z["T512"], z["D512"]; assert list(z["sha"]) == [r["sha256"] for r in rr]
else:
    def one(r):
        t, d = masks(r); return geometry(t), np.packbits(r512(t)), np.packbits(r512(d))
    res = Parallel(n_jobs=4)(delayed(one)(r) for r in rr)
    G = np.array([a for a, _, _ in res]); T512 = np.array([b for _, b, _ in res]); D512 = np.array([d for _, _, d in res])
    np.savez(CP, G=G, T512=T512, D512=D512, sha=np.array([r["sha256"] for r in rr]))
unpack = lambda p: np.unpackbits(p)[:512 * 512].reshape(512, 512).astype(bool)
util.timing("Q2_features", time.time() - T0)
OUT = {"spec": "pre-registration Amendment 3, Q2", "label": LAB, "n": pc.desc(rr), "features": FEAT,
       "undefined_counts": {f: int(np.isnan(G[:, i]).sum()) for i, f in enumerate(FEAT)}}

# ---------------------------------------------------------------- locked LR with fold-median imputation
def imp_fit(Xtr, ytr):
    med = np.nanmedian(Xtr, axis=0); med = np.where(np.isnan(med), 0.0, med)
    fill = lambda Z: np.where(np.isnan(Z), med, Z)
    f = pc.fit(fill(Xtr), ytr); return lambda Z: f(fill(Z))
def within_imp(X, yy, cc):
    per, oofs = [], []
    for s in pc.SEEDS:
        o, b = pc.cv_oof(X, yy, cc, s, fitter=imp_fit); per.append(b); oofs.append(o)
    d = {"mean_bacc_locked_def": float(np.mean(per)), "seed_SD": float(np.std(per, ddof=1)), "per_seed": per}
    d.update(pp.seedpooled_ci(yy, cc, oofs)); return d, oofs
def std_coefs(X, yy):
    med = np.nanmedian(X, axis=0); Xf = np.where(np.isnan(X), med, X); sc = StandardScaler().fit(Xf)
    clf = LogisticRegression(C=1.0, solver="lbfgs", tol=1e-8, max_iter=100000, class_weight="balanced").fit(sc.transform(Xf), yy)
    return {f: float(w) for f, w in zip(FEAT, clf.coef_[0])}

# ---------------------------------------------------------------- (a) geometry probe
wa, oof_geo = within_imp(G, y, c)
VA = "If geometry-only balanced accuracy has a seed-pooled CI lower bound > 0.60, scan geometry carries class information in SP_clean, and the guide-region signal is at least partly an acquisition confound."
OUT["a_geometry"] = {"within_SP_clean": wa, "standardised_coefficients_all_data": std_coefs(G, y),
                     "class_medians": {f: {"HC": float(np.nanmedian(G[y == 0, i])), "PD": float(np.nanmedian(G[y == 1, i]))} for i, f in enumerate(FEAT)},
                     "verdict_line": VA, "lower_bound": wa["seed_pooled_CI"]["bacc"][0],
                     "verdict": "scan geometry carries class information in SP_clean; the guide-region signal is at least partly an acquisition confound" if wa["seed_pooled_CI"]["bacc"][0] > 0.60
                     else "the verdict-line condition is not met (seed-pooled CI lower bound <= 0.60)"}
print("(a)", round(wa["seed_mean_pooled_oof"]["bacc"], 3), np.round(wa["seed_pooled_CI"]["bacc"], 3), "auc", round(wa["seed_mean_pooled_oof"]["auc"], 3), flush=True)
hp = np.array([r["dataset"] == "HandPD" for r in rr])
wa2, _ = within_imp(G[hp], y[hp], c[hp])
OUT["a2_geometry_within_HandPD_only"] = {"label": "descriptive extra (Amendment 3)", "n": pc.desc([r for r, k in zip(rr, hp) if k]), "within": wa2,
                                         "standardised_coefficients_all_data": std_coefs(G[hp], y[hp])}
print("(a2)", round(wa2["seed_mean_pooled_oof"]["bacc"], 3), np.round(wa2["seed_pooled_CI"]["bacc"], 3), flush=True)
pc.save_json("Q2_guide_source.json", OUT)

# ---------------------------------------------------------------- (b) registered occlusion
SC = np.round(np.arange(0.90, 1.1001, 0.02), 2); RO = np.arange(-6, 7, 2)
def warp(m, s, r):
    th = np.radians(r); Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); A = Rm.T / s  # output -> input
    ctr = np.array([255.5, 255.5]); off = ctr - A @ ctr
    return ndimage.affine_transform(m.astype(np.float32), A, offset=off, order=0, output_shape=(512, 512), cval=0.0) > 0.5
def register(mov, Fref):
    best = (-1, None)
    for s in SC:
        for r in RO:
            w = warp(mov, s, r); P = np.zeros((1024, 1024), np.float32); P[:512, :512] = w
            cc = sfft.irfft2(Fref * np.conj(sfft.rfft2(P, workers=1)), s=(1024, 1024), workers=1)
            k = int(np.argmax(cc)); v = float(cc.flat[k])
            if v > best[0]: best = (v, (float(s), int(r), k // 1024, k % 1024))
    s, r, dy, dx = best[1]; dy = dy - 1024 if dy >= 512 else dy; dx = dx - 1024 if dx >= 512 else dx
    P = np.zeros((1024, 1024), bool); P[:512, :512] = warp(mov, s, r); P = np.roll(P, (dy, dx), axis=(0, 1))
    return P[:512, :512], {"scale": s, "rot_deg": r, "dy": int(dy), "dx": int(dx), "overlap": int(round(best[0]))}
RP = os.path.join(pc.CACHE, "q2_registered.npz"); B = {"label": LAB, "search": {"scales": SC.tolist(), "rotations_deg": RO.tolist(), "translation": "FFT cross-correlation, zero-padded to 1024 (linear)"}}
src = np.array([r["dataset"] for r in rr]); base = np.array([os.path.basename(r["path"]) for r in rr])
REG = np.zeros((N, 512, 512), bool); params = [None] * N; refs = {}
if os.path.exists(RP):
    z = np.load(RP); REG = np.array([unpack(p) for p in z["REG"]]); params = json.loads(str(z["params"])); refs = json.loads(str(z["refs"]))
else:
    t1 = time.time()
    for ds in ("HandPD", "NewHandPD"):
        idx = np.where(src == ds)[0]; hc = idx[y[idx] == 0]; ref = hc[np.argsort(base[hc], kind="stable")[0]]; refs[ds] = {"index": int(ref), "file": rr[ref]["file"]}
        Rm = unpack(T512[ref]); P = np.zeros((1024, 1024), np.float32); P[:512, :512] = Rm; Fref = sfft.rfft2(P)
        todo = [i for i in idx if i != ref]
        res = Parallel(n_jobs=4, verbose=2)(delayed(register)(unpack(T512[i]), Fref) for i in todo)
        for i, (m, pr) in zip(todo, res): REG[i] = m; params[i] = pr
        REG[ref] = Rm; params[ref] = {"scale": 1.0, "rot_deg": 0, "dy": 0, "dx": 0, "overlap": int(Rm.sum()), "reference": True}
        util.timing(f"Q2_register_{ds}", time.time() - t1)
    np.savez(RP, REG=np.array([np.packbits(m) for m in REG]), params=json.dumps(params), refs=json.dumps(refs))
B["references"] = refs; Gd, iou = {}, np.zeros(N)
for ds in ("HandPD", "NewHandPD"):
    idx = np.where(src == ds)[0]; Gd[ds] = REG[idx].mean(0) > 0.5
    for i in idx:
        u = (REG[i] | Gd[ds]).sum(); iou[i] = (REG[i] & Gd[ds]).sum() / u if u else 0.0
    q = np.percentile(iou[idx], [0, 25, 50, 75, 100])
    B[f"{ds}_IoU"] = {"n": int(len(idx)), "min": q[0], "q25": q[1], "median": q[2], "q75": q[3], "max": q[4], "guide_pixels": int(Gd[ds].sum())}
    B[f"{ds}_chosen_params"] = {"scale_counts": {str(s): int(sum(params[i]["scale"] == s for i in idx)) for s in SC.tolist()},
                                "rot_counts": {str(r): int(sum(params[i]["rot_deg"] == r for i in idx)) for r in RO.tolist()}}
print("(b) IoU", {ds: round(B[f"{ds}_IoU"]["median"], 3) for ds in Gd}, flush=True)
passed = all(B[f"{ds}_IoU"]["median"] >= 0.5 for ds in Gd); B["registration_check"] = "passed" if passed else "registration failed"
VB = "If occlusion fraction alone has seed-pooled AUROC CI lower bound > 0.60, occlusion of the guide by the drawn path is a carrier of the guide-region signal."
occ = None
if passed:
    occ = np.array([(Gd[src[i]] & ~REG[i]).sum() / Gd[src[i]].sum() for i in range(N)]); ink = np.array([unpack(D512[i]).sum() for i in range(N)])
    B["spearman_occlusion_vs_ink"] = {"pooled": float(spearmanr(occ, ink).correlation), "HC": float(spearmanr(occ[y == 0], ink[y == 0]).correlation),
                                      "PD": float(spearmanr(occ[y == 1], ink[y == 1]).correlation)}
    wb, _ = within_imp(occ[:, None], y, c); B["occlusion_within_SP_clean"] = wb; B["verdict_line"] = VB
    B["verdict"] = ("occlusion of the guide by the drawn path is a carrier of the guide-region signal" if wb["seed_pooled_CI"]["auc"][0] > 0.60
                    else "the verdict-line condition is not met (seed-pooled AUROC CI lower bound <= 0.60)")
    B["occlusion_class_medians"] = {"HC": float(np.median(occ[y == 0])), "PD": float(np.median(occ[y == 1]))}
    print("(b) occ", round(wb["seed_mean_pooled_oof"]["auc"], 3), np.round(wb["seed_pooled_CI"]["auc"], 3), flush=True)
else:
    B["result"] = "registration failed; (b) stopped as pre-registered"; B["verdict_line"] = VB; B["verdict"] = "not evaluated (registration failed)"
OUT["b_registered_occlusion"] = B; pc.save_json("Q2_guide_source.json", OUT)

# ---------------------------------------------------------------- (c) combined models
C_ = {"label": "descriptive (Amendment 3, Q2c)"}
if occ is not None:
    wc, _ = within_imp(np.c_[G, occ], y, c); C_["geometry_plus_occlusion"] = wc
else:
    C_["geometry_plus_occlusion"] = "not computed: registration failed, so (c) uses geometry only (pre-registered)"
XT = pc.feats(rr, "templ", lambda r: pc.render(pc.load(r), "templ"))
wt, oof_t = within_imp(XT, y, c); wtg, oof_tg = within_imp(np.c_[XT, G], y, c)
d = pp.seedpooled_paired(y, c, oof_tg, oof_t)
C_["templ_cnn"] = wt; C_["templ_cnn_plus_geometry"] = wtg; C_["paired_templ_plus_geometry_minus_templ"] = d
C_["reading"] = "changes balanced accuracy" if (d["seed_pooled_CI"]["d_bacc"][0] > 0 or d["seed_pooled_CI"]["d_bacc"][1] < 0) else "no detectable change (seed-pooled CI of delta bacc includes 0)"
C_["check_templ_reproduces_P3"] = {"this_run": wt["seed_mean_pooled_oof"]["bacc"], "P3": json.load(open(os.path.join(pc.RES, "P3_seedpooled.json")))["decomposition"]["templ"]["seed_mean_pooled_oof"]["bacc"]}
print("(c)", round(d["point_seed_mean"]["d_bacc"], 3), np.round(d["seed_pooled_CI"]["d_bacc"], 3), C_["reading"], flush=True)
OUT["c_combined"] = C_; util.timing("Q2", time.time() - T0)
cw = pc.save_json("Q2_guide_source.json", OUT); print("CW", cw)
