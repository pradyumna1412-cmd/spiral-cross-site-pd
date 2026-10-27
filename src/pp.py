"""PLOS protocol helpers built on pc.py (PREREG.md Common definitions, P2 and P3): full cell metrics, label-permutation test,
source-OOF / oracle thresholds, seed-pooled bootstrap CIs, bootstrap p-values."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from scipy.stats import rankdata
import common as pc
NPERM = 10000
def met_t(y, p, t=0.5):
    yh = (p >= t).astype(int)
    return {"bacc": float(balanced_accuracy_score(y, yh)), "sens": float(yh[y == 1].mean()), "spec": float(1 - yh[y == 0].mean())}
def best_threshold(y, p):
    """Youden J (= sens + spec - 1 = 2*(bacc - 0.5)) maximiser over unique scores, rule PD if p >= t; ties -> closest to 0.5. Returns (t, J)."""
    best, bt = -1.0, None
    for t in np.unique(p):
        yh = p >= t; j = yh[y == 1].mean() + (1 - yh[y == 0].mean()) - 1
        if j > best + 1e-12 or (abs(j - best) <= 1e-12 and abs(t - .5) < abs(bt - .5)): best, bt = j, t
    return float(bt), float(best)
def perm_test(y, c, p, n=NPERM, seed=0):
    """Permute labels across test clusters (cluster keeps one label). Two-sided around 0.5 for bacc and AUROC."""
    cl = np.array(sorted(set(c))); cy = np.array([y[c == k][0] for k in cl]); idx = np.searchsorted(cl, c)
    rk = rankdata(p); yh = (p >= .5).astype(int); rng = np.random.default_rng(seed)
    def stats(yy):
        n1 = yy.sum(); n0 = len(yy) - n1
        auc = (rk[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        return 0.5 * (yh[yy == 1].mean() + 1 - yh[yy == 0].mean()), auc
    ob, oa = stats(y); cb = ca = 0
    for _ in range(n):
        yy = rng.permutation(cy)[idx]; b, a = stats(yy)
        cb += abs(b - .5) >= abs(ob - .5) - 1e-12; ca += abs(a - .5) >= abs(oa - .5) - 1e-12
    return {"n_perm": n, "bacc_obs": float(ob), "auc_obs": float(oa), "p_bacc": (1 + int(cb)) / (1 + n), "p_auc": (1 + int(ca)) / (1 + n),
            "method": "cluster labels permuted across test clusters, scores fixed, two-sided |stat-0.5|"}
def source_oof(X, rr, seed=0):
    y, c = pc.y_of(rr), pc.c_of(rr); d = pc.desc(rr)
    if min(d["PD_clusters"], d["HC_clusters"]) < 5: return None
    o, _ = pc.cv_oof(X, y, c, seed); return o
def reading(ci_auc, ci_bacc):
    if ci_auc[1] < .5: return "systematic inversion of the score ranking"
    if ci_bacc[1] < .5: return "below-chance thresholded performance without evidence of systematic inversion"
    return "neither reading rule fires"
def cell(Xa, ra, Xb, rb, label="", src_oof=None, perm=True):
    """All P2 metrics for one transfer cell. Returns (dict, test scores)."""
    d, p = pc.transfer(Xa, ra, Xb, rb); y, c = pc.y_of(rb), pc.c_of(rb)
    d["label"] = label; d["underpowered"] = bool(d["n_test"]["PD_clusters"] < 5)
    if perm: d["permutation"] = perm_test(y, c, p)
    so = src_oof if src_oof is not None else source_oof(Xa, ra)
    if so is None: d["source_oof_threshold"] = "not computed (source has < 5 PD or HC clusters; 5-fold stratified CV undefined)"
    else:
        t, j = best_threshold(pc.y_of(ra), so)
        d["source_oof_threshold"] = {"t": t, "source_J": j, "target": met_t(y, p, t), "CI": pc.boot(y, c, lambda i: met_t(y[i], p[i], t))}
    t, j = best_threshold(y, p)
    d["oracle_threshold"] = {"label": "oracle, not a valid estimate", "t": t, "J": float(j), "bacc": float(0.5 + j / 2), **met_t(y, p, t)}
    d["reading"] = reading(d["CI"]["auc"], d["CI"]["bacc"])
    return d, p
def _bm(yy, pp): return {"bacc": float(balanced_accuracy_score(yy, pp >= .5)), "auc": float(roc_auc_score(yy, pp))}
def seedpooled_ci(y, c, oofs, n=pc.NB, seed=pc.BSEED, strata=None):
    """Per draw: resample clusters within strata, metric on each seed's OOF, average over seeds."""
    pt = {k: float(np.mean([_bm(y, o)[k] for o in oofs])) for k in ("bacc", "auc")}
    ci = pc.boot(y, c, lambda i: {k: float(np.mean([v[k] for v in [_bm(y[i], o[i]) for o in oofs]])) for k in pt}, strata=strata, n=n, seed=seed)
    return {"seed_mean_pooled_oof": pt, "seed_pooled_CI": ci}
def _pd(yy, pa, pb): return {"d_bacc": balanced_accuracy_score(yy, pa >= .5) - balanced_accuracy_score(yy, pb >= .5), "d_auc": roc_auc_score(yy, pa) - roc_auc_score(yy, pb)}
def seedpooled_paired(y, c, oa, ob, n=pc.NB, seed=pc.BSEED):
    pt = {k: float(np.mean([_pd(y, a, b)[k] for a, b in zip(oa, ob)])) for k in ("d_bacc", "d_auc")}
    ci = pc.boot(y, c, lambda i: {k: float(np.mean([_pd(y[i], a[i], b[i])[k] for a, b in zip(oa, ob)])) for k in pt}, n=n, seed=seed)
    s0 = {"bacc": pc.paired(y, c, oa[0], ob[0], "bacc"), "auc": pc.paired(y, c, oa[0], ob[0], "auc")}
    return {"point_seed_mean": pt, "seed_pooled_CI": ci, "seed0_paired": s0,
            "per_seed_d_bacc": [float(_pd(y, a, b)["d_bacc"]) for a, b in zip(oa, ob)]}
def within_full(X, rr):
    """pc.within + seed-pooled CI (P3). Returns (dict, oofs)."""
    w, oofs = pc.within(X, rr); y, c = pc.y_of(rr), pc.c_of(rr)
    w.update(seedpooled_ci(y, c, oofs)); return w, oofs
def sep_full(Xa, ra, Xb, rb, seeds=pc.SEEDS):
    """pc.sep re-implemented to keep each seed's OOF, plus seed-pooled CI (clusters resampled within site). Point = pc.sep definition."""
    from sklearn.model_selection import StratifiedGroupKFold
    Z = np.vstack([Xa, Xb]); s = np.r_[np.zeros(len(ra)), np.ones(len(rb))].astype(int)
    g = np.r_[["A|" + x for x in pc.c_of(ra)], ["B|" + x for x in pc.c_of(rb)]]; per, oofs = [], []
    for sd in seeds:
        oof = np.zeros(len(s)); fb = []
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(Z, s, g):
            p = pc.fit(Z[tr], s[tr])(Z[te]); oof[te] = p; fb.append(balanced_accuracy_score(s[te], p >= .5))
        per.append(float(np.mean(fb))); oofs.append(oof)
    bb = lambda yy, pp: float(balanced_accuracy_score(yy, pp >= .5))
    out = {"n_a": pc.desc(ra), "n_b": pc.desc(rb), "mean": float(np.mean(per)), "seed_SD": float(np.std(per, ddof=1)), "per_seed": per,
           "seed0_pooled_oof_bacc": bb(s, oofs[0]), "seed0_CI": pc.boot(s, g, lambda i: {"b": bb(s[i], oofs[0][i])}, strata=s)["b"],
           "seed_mean_pooled_oof_bacc": float(np.mean([bb(s, o) for o in oofs])),
           "seed_pooled_CI": pc.boot(s, g, lambda i: {"b": float(np.mean([bb(s[i], o[i]) for o in oofs]))}, strata=s)["b"]}
    return out
def boot_p(vals):
    v = np.asarray(vals); return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
def binr(im):
    """bin render: dark (lum < 150) black on white; colour removed, everything dark kept."""
    from PIL import Image
    a = np.asarray(im.convert("RGB")).astype(int); lum, _ = pc.lum_blu(a); out = np.full(a.shape, 255, np.uint8); out[lum < 150] = 0
    return Image.fromarray(out)
