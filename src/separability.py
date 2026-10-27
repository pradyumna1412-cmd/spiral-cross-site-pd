"""P4 Is separability informative? (descriptive). Spec: PREREG.md P4. Output: results/P4_separability.json"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as pc, pp, util
T = util.Timer("P4"); T.__enter__()
def draw(rr): return pc.feats(rr, "draw", lambda r: pc.render(pc.load(r), "draw"))
def binf(rr): return pc.feats(rr, "bin", lambda r: pp.binr(pc.load(r)))
SP, P = pc.S("SP_clean"), pc.S("ParkD")
OUT = {"spec": "PREREG.md P4", "label": "descriptive", "representation": "SP_clean/HandPD/NH_new: draw (blue-ink mask); ParkD: bin (dark mask)"}
a_all = pp.sep_full(draw(SP), SP, binf(P), P); a_hc = pp.sep_full(draw(pc.S("SP_clean", True)), pc.S("SP_clean", True), binf(pc.S("ParkD", True)), pc.S("ParkD", True))
OUT["a_SPclean_draw_vs_ParkD_bin"] = {"all": a_all, "controls_only": a_hc}
print("a", round(a_all["mean"], 3), np.round(a_all["seed_pooled_CI"], 3), round(a_hc["mean"], 3), np.round(a_hc["seed_pooled_CI"], 3), flush=True)
b = pp.sep_full(draw(pc.S("HandPD", True)), pc.S("HandPD", True), draw(pc.S("NH_new", True)), pc.S("NH_new", True))
OUT["b_HandPD_HC_vs_NH_new_HC_draw"] = b; print("b", round(b["mean"], 3), np.round(b["seed_pooled_CI"], 3), flush=True)
pc.save_json("P4_separability.json", OUT)
def halves(rr, X, k):
    rng = np.random.default_rng(k); c, y = pc.c_of(rr), pc.y_of(rr); A = set()
    for lab in (0, 1):
        cl = np.array(sorted(set(c[y == lab]))); rng.shuffle(cl); A |= set(cl[: len(cl) // 2])
    ia = [i for i in range(len(rr)) if c[i] in A]; ib = [i for i in range(len(rr)) if c[i] not in A]
    return pp.sep_full(X[ia], [rr[i] for i in ia], X[ib], [rr[i] for i in ib])
null = {}
for nm, rr, X in [("SP_clean_halves_draw", SP, draw(SP)), ("ParkD_halves_bin", P, binf(P))]:
    v = [halves(rr, X, k)["mean"] for k in range(10)]; null[nm] = {"per_split": v, "mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))}
    print(nm, np.round(v, 3), flush=True)
# site-label permutation null
Xa, Xb = draw(SP), binf(P); rows = SP + P; X = np.vstack([Xa, Xb]); c = pc.c_of(rows)
cl = np.array(sorted(set(c))); site = {k: 0 for k in set(pc.c_of(SP))}; site.update({k: 1 for k in set(pc.c_of(P))})
lab = np.array([site[k] for k in cl]); rng = np.random.default_rng(0); vals = []
for i in range(200):
    pl = dict(zip(cl, rng.permutation(lab))); m = np.array([pl[x] for x in c])
    ra = [r for r, z in zip(rows, m) if z == 0]; rb = [r for r, z in zip(rows, m) if z == 1]
    vals.append(pc.sep(X[m == 0], ra, X[m == 1], rb)["mean"])
    if i % 20 == 0: print("perm", i, round(vals[-1], 3), flush=True)
vals = np.array(vals); obs = a_all["mean"]
null["site_permutation_SPclean_draw_vs_ParkD_bin"] = {"n_perm": 200, "values": vals.tolist(), "mean": float(vals.mean()), "p95": float(np.percentile(vals, 95)),
                                                     "max": float(vals.max()), "observed": obs, "p": float((1 + (vals >= obs).sum()) / 201)}
OUT["c_null_references"] = null
sat = a_all["mean"] >= 0.95
OUT["verdict"] = {"line": "If (a) remains >= 0.95 after colour and guide are removed, separability at this site pair is reported as saturated and therefore uninformative about the size of the shift.",
                  "a_mean": a_all["mean"], "a_controls_mean": a_hc["mean"],
                  "result": "saturated and therefore uninformative about the size of the shift" if sat else "not saturated (< 0.95)"}
cw = pc.save_json("P4_separability.json", OUT); print(OUT["verdict"], "CW", cw); T.__exit__(None, None, None)
