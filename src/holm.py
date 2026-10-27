"""P9 confirmatory family T1-T6 with Holm correction. Spec: PREREG.md 'Confirmatory family' and P9. Output: results/P9_holm.json
Run twice (after P7a and after P8); the second run is the reported one (same seeds -> identical numbers)."""
import sys, os, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as pc, pp, util
T = util.Timer("P9"); T.__enter__()
NB = 10000
def bacc(y, p): yh = p >= .5; return 0.5 * (yh[y == 1].mean() + 1 - yh[y == 0].mean())
def bvals(y, c, fn, n=NB, seed=0):
    rng = np.random.default_rng(seed); cl = np.array(sorted(set(c))); st = np.array([y[c == k][0] for k in cl]); ib = {k: np.where(c == k)[0] for k in cl}
    out = np.empty(n)
    for b in range(n):
        pick = np.concatenate([rng.choice(cl[st == s], (st == s).sum()) for s in (0, 1)]); out[b] = fn(np.concatenate([ib[k] for k in pick]))
    return out
def summ(pt, v): return {"point": float(pt), "CI95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], "p": pp.boot_p(v), "n_draws": len(v)}
SP, P, NHd = pc.S("SP_clean"), pc.S("ParkD"), pc.S("NH_ddp")
rgb = lambda rr: pc.feats(rr, "rgb", pc.load)
yS, cS, yP, cP = pc.y_of(SP), pc.c_of(SP), pc.y_of(P), pc.c_of(P)
OUT = {"spec": "PREREG.md Confirmatory family; P9", "run": datetime.datetime.now().isoformat(timespec="seconds"),
       "honest_status": "T1-T4 were computed in earlier runs before this protocol and are re-tested here, not newly predicted. T5 and T6 are new tests.", "tests": {}}
# T1
_, sA0 = pc.transfer(rgb(SP), SP, rgb(P), P); pt = pp.perm_test(yP, cP, sA0)
OUT["tests"]["T1"] = {"what": "SP_clean->ParkD bacc vs 0.5 (label permutation)", "point": pt["bacc_obs"], "p": pt["p_bacc"], "n_perm": pt["n_perm"]}
# T2
oS = [pc.cv_oof(rgb(SP), yS, cS, s)[0] for s in pc.SEEDS]
wv = bvals(yS, cS, lambda i: np.mean([bacc(yS[i], o[i]) for o in oS]), seed=1); tv = bvals(yP, cP, lambda i: bacc(yP[i], sA0[i]), seed=2)
w_pt = float(np.mean([bacc(yS, o) for o in oS])); OUT["tests"]["T2"] = {"what": "within-SP_clean (seed-mean pooled-OOF bacc) minus SP_clean->ParkD bacc; unpaired cluster bootstrap",
    "within_point": w_pt, "transfer_point": float(bacc(yP, sA0)), **summ(w_pt - bacc(yP, sA0), wv - tv)}
# T3
oT = [pc.cv_oof(pc.feats(SP, "templ", lambda r: pc.render(pc.load(r), "templ")), yS, cS, s)[0] for s in pc.SEEDS]
f3 = lambda i: np.mean([bacc(yS[i], a[i]) - bacc(yS[i], b[i]) for a, b in zip(oS, oT)])
OUT["tests"]["T3"] = {"what": "full - template-only within SP_clean, seed-pooled paired cluster bootstrap", **summ(f3(np.arange(len(yS))), bvals(yS, cS, f3, seed=3))}
# T4
from align_test import op_int, stats
Xc = pc.feats(P, "al_int_toSP", lambda r: op_int(pc.load(r), stats(SP)))
_, sC = pc.transfer(rgb(SP), SP, Xc, P); f4 = lambda i: bacc(yP[i], sC[i]) - bacc(yP[i], sA0[i])
OUT["tests"]["T4"] = {"what": "align C-intensity minus baseline, SP_clean->ParkD bacc, paired (ParkD mapped to SP_clean luminance mean/SD; align_test.op_int)",
                      **summ(f4(np.arange(len(yP))), bvals(yP, cP, f4, seed=4))}
# T5
Fd = pc.feats(SP, "draw", lambda r: pc.render(pc.load(r), "draw")); Fb = lambda rr: pc.feats(rr, "bin", lambda r: pp.binr(pc.load(r)))
_, sA3 = pc.transfer(Fd, SP, Fb(P), P); _, sA2 = pc.transfer(Fb(SP), SP, Fb(P), P); f5 = lambda i: bacc(yP[i], sA3[i]) - bacc(yP[i], sA2[i])
OUT["tests"]["T5"] = {"what": "P5 A3 - A2 (SP_clean draw vs bin training; ParkD bin test), paired", **summ(f5(np.arange(len(yP))), bvals(yP, cP, f5, seed=5))}
# T6
_, s6 = pc.transfer(rgb(P), P, rgb(NHd), NHd); p6 = pp.perm_test(pc.y_of(NHd), pc.c_of(NHd), s6)
OUT["tests"]["T6"] = {"what": "ParkD->NH_ddp AUROC vs 0.5 (label permutation, cluster-grouped)", "point": p6["auc_obs"], "p": p6["p_auc"], "n_perm": p6["n_perm"]}
# Holm
ks = ["T1", "T2", "T3", "T4", "T5", "T6"]; ps = np.array([OUT["tests"][k]["p"] for k in ks]); order = np.argsort(ps); adj = np.empty(6); run = 0
for r, i in enumerate(order): run = max(run, min(1.0, (6 - r) * ps[i])); adj[i] = run
for k, a in zip(ks, adj): OUT["tests"][k]["p_holm"] = float(a); OUT["tests"][k]["rejects_at_0.05"] = bool(a < 0.05)
for k in ks:
    t = OUT["tests"][k]; res = (1 / (1 + t["n_perm"])) if "n_perm" in t else 2 / t["n_draws"]
    t["p_display"] = f"< {res:.4f}" if t["p"] < res else f"{t['p']:.4f}"
    t["p_holm_display"] = f"< {6 * res:.4f}" if t["p"] < res else f"{t['p_holm']:.4f}"
OUT["p_resolution_note"] = "bootstrap p resolution with 10,000 draws is 2/10,000; a bootstrap p of 0 is reported as < 0.0002 (Holm-adjusted < 0.0012)"
for k in ks: print(k, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in OUT["tests"][k].items() if kk not in ("what",)}, flush=True)
cw = pc.save_json("P9_holm.json", OUT); print("CW", cw); T.__exit__(None, None, None)
