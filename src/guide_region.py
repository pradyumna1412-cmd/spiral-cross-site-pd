"""P5 Guide-region analysis (formerly 'template shortcut'). Spec: PREREG.md P5. Output: results/P5_guide_region.json"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import common as pc, pp, util
T = util.Timer("P5"); T.__enter__()
SP, P = pc.S("SP_clean"), pc.S("ParkD")
MK = {"rgb": pc.load, "bin": lambda r: pp.binr(pc.load(r)), "draw": lambda r: pc.render(pc.load(r), "draw"), "templ": lambda r: pc.render(pc.load(r), "templ")}
def F(rr, k): return pc.feats(rr, k, MK[k])
OUT = {"spec": "PREREG.md P5", "label": "descriptive except A3-A2 (T5, confirmatory; p in P9)", "arms": {}}
p1 = json.load(open(os.path.join(pc.RES, "P1_characterisation.json")))
OUT["ParkD_guide_marks"] = {"result": "not separable",
    "reason": "ParkD drawings are neutral pencil: no pre-specified colour or intensity criterion distinguishes a printed guide from the drawing "
              f"(blue-ink fraction max {p1['ParkD_guide_marks']['blue_ink_frac_max']:.2e}, images with any blue-ink pixel {p1['ParkD_guide_marks']['images_with_any_blue_ink']} of 102; "
              "visual inspection of S_examples.png shows no printed guide spiral)", "source": "results/P1_characterisation.json"}
src = {k: pp.source_oof(F(SP, k), SP) for k in ("rgb", "bin", "draw", "templ")}
ARMS = [("A0", "rgb", "rgb"), ("A1", "rgb", "bin"), ("A2", "bin", "bin"), ("A3", "draw", "bin"), ("A4", "templ", "bin")]
S = {}
for nm, tr, te in ARMS:
    d, S[nm] = pp.cell(F(SP, tr), SP, F(P, te), P, f"SP_clean {tr} -> ParkD {te}", src_oof=src[tr]); OUT["arms"][nm] = d
    print(nm, round(d["point"]["bacc"], 3), np.round(d["CI"]["bacc"], 3), "auc", round(d["point"]["auc"], 3), np.round(d["CI"]["auc"], 3), "p", d["permutation"]["p_bacc"], d["permutation"]["p_auc"], flush=True)
d, _ = pp.cell(F(P, "bin"), P, F(SP, "draw"), SP, "ParkD bin -> SP_clean draw (reverse)"); OUT["arms"]["R3"] = d
print("R3", round(d["point"]["bacc"], 3), np.round(d["CI"]["bacc"], 3), round(d["point"]["auc"], 3), d["reading"], flush=True)
y, c = pc.y_of(P), pc.c_of(P); OUT["paired"] = {}
for a, b in [("A3", "A2"), ("A3", "A0"), ("A2", "A0"), ("A1", "A0"), ("A4", "A2"), ("A3", "A4")]:
    OUT["paired"][f"{a}-{b}"] = {"bacc": pc.paired(y, c, S[a], S[b], "bacc"), "auc": pc.paired(y, c, S[a], S[b], "auc"),
                                 "label": "T5 primary (confirmatory)" if (a, b) == ("A3", "A2") else "descriptive"}
    print(a, "-", b, OUT["paired"][f"{a}-{b}"]["bacc"], flush=True)
ci = OUT["paired"]["A3-A2"]["bacc"]["CI"]
OUT["T5_verdict"] = {"line": "If the CI of A3 - A2 lies above 0, removing the guide from the training images improves transfer; if below 0, it harms transfer; otherwise no detectable effect of the guide on transfer.",
                     "CI": ci, "result": "removing the guide from the training images improves transfer" if ci[0] > 0 else ("removing the guide harms transfer" if ci[1] < 0 else "no detectable effect of the guide on transfer")}
pc.save_json("P5_guide_region.json", OUT)
# ---- within SP_clean arms + information overlap
ys, cs = pc.y_of(SP), pc.c_of(SP); W, O = {}, {}
for k in ("rgb", "bin", "draw", "templ"):
    W[k], O[k] = pp.within_full(F(SP, k), SP); print("within", k, round(W[k]["mean_bacc"], 3), np.round(W[k]["seed_pooled_CI"]["bacc"], 3), flush=True)
Xc = np.hstack([F(SP, "templ"), F(SP, "draw")]); W["concat_templ_draw"], O["concat"] = pp.within_full(Xc, SP)
OUT["within_SP_clean"] = W
rho = [float(spearmanr(O["templ"][s], O["draw"][s]).correlation) for s in range(5)]
OUT["overlap_i_spearman_templ_vs_draw_oof"] = {"per_seed": rho, "mean": float(np.mean(rho)), "range": [min(rho), max(rho)]}
OUT["overlap_ii_concat_minus_draw"] = pp.seedpooled_paired(ys, cs, O["concat"], O["draw"])
print("i", OUT["overlap_i_spearman_templ_vs_draw_oof"], "ii", OUT["overlap_ii_concat_minus_draw"]["point_seed_mean"], OUT["overlap_ii_concat_minus_draw"]["seed_pooled_CI"], flush=True)
pc.save_json("P5_guide_region.json", OUT)
# ---- (iii) guide occlusion
def masks512(r):
    a = np.asarray(pc.load(r)).astype(int); lum, blu = pc.lum_blu(a); dark = lum < 150
    tm = Image.fromarray(((dark & (np.abs(blu) <= 15)) * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST)
    ink = Image.fromarray(((dark & (blu > 25)) * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST)
    return np.asarray(tm) > 0, np.asarray(ink) > 0
hset = {r["sha256"] for r in pc.S("HandPD")}
M = [masks512(r) for r in SP]; src_of = np.array(["HandPD" if r["sha256"] in hset else "NH_new" for r in SP])
iii = {"label": "descriptive"}; guide = {}; iou = np.zeros(len(SP))
for s in ("HandPD", "NH_new"):
    idx = np.where(src_of == s)[0]; g = np.mean([M[i][0] for i in idx], 0) > 0.5; guide[s] = g
    for i in idx:
        t = M[i][0]; iou[i] = (t & g).sum() / max((t | g).sum(), 1)
    iii[f"{s}_median_IoU"] = float(np.median(iou[idx])); iii[f"{s}_n"] = int(len(idx)); iii[f"{s}_guide_pixels"] = int(g.sum())
if min(iii["HandPD_median_IoU"], iii["NH_new_median_IoU"]) < 0.5:
    iii["result"] = "skipped: registration too poor (median IoU of template mask with site-mean guide < 0.5 in at least one source)"
else:
    occ = np.array([1 - (M[i][0] & guide[src_of[i]]).sum() / guide[src_of[i]].sum() for i in range(len(SP))]); ink = np.array([M[i][1].sum() for i in range(len(SP))])
    iii["occlusion_vs_ink_spearman"] = {"pooled": float(spearmanr(occ, ink).correlation),
                                        "PD": float(spearmanr(occ[ys == 1], ink[ys == 1]).correlation), "HC": float(spearmanr(occ[ys == 0], ink[ys == 0]).correlation)}
    iii["occlusion_median"] = {"PD": float(np.median(occ[ys == 1])), "HC": float(np.median(occ[ys == 0]))}
    iii["result"] = "computed"
OUT["overlap_iii_guide_occlusion"] = iii; print("iii", iii, flush=True)
cw = pc.save_json("P5_guide_region.json", OUT); print(OUT["T5_verdict"], "CW", cw); T.__exit__(None, None, None)
