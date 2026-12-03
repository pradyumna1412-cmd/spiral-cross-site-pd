"""Step B (RECONSTRUCTIONS): template robustness on SP_clean. Spec: PREREG.md Step B. Output: results/step_B.json"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score
import rc

T = [8, 10, 12, 15, 18, 20, 25]
rr = rc.S("SP_clean"); y, c = rc.y_of(rr), rc.c_of(rr)
OUT = {"spec": "PREREG.md Step B (RECONSTRUCTIONS)", "n": rc.desc(rr)}

# per-image masks at native resolution
F = {t: [] for t in T}; R1, R2 = [], []
for r in rr:
    a = np.asarray(rc.load(r)).astype(int); lum, blu = rc.lum_blu(a); dark = lum < 150
    for t in T: F[t].append(float((dark & (np.abs(blu) <= t)).mean()))
    ink = dark & (blu > 25); tm = dark & (np.abs(blu) <= 15)
    near = ndimage.binary_dilation(ink, structure=np.ones((5, 5), bool))
    R1.append(float((tm & near).sum() / max(tm.sum(), 1))); R2.append(float((dark & (blu > 15) & (blu <= 25)).mean()))
F = {t: np.array(v) for t, v in F.items()}; R1 = np.array(R1); R2 = np.array(R2)

# ---------------- B1
b1 = {"per_t": {}}
for t in T:
    b1["per_t"][str(t)] = {"image_auc": float(roc_auc_score(y, F[t])), "mean_PD": float(F[t][y == 1].mean()), "mean_HC": float(F[t][y == 0].mean()),
                           "sign_PD_minus_HC": int(np.sign(F[t][y == 1].mean() - F[t][y == 0].mean()))}
w, _ = rc.within(F[15][:, None], rr); b1["f15_single_feature_LR"] = w
signs = [b1["per_t"][str(t)]["sign_PD_minus_HC"] for t in T]; b1["sign_changes_across_T"] = bool(len(set(signs)) > 1)
cond = [w["mean_bacc"] <= 0.60, b1["sign_changes_across_T"]]
b1["verdict"] = "replicates" if all(cond) else ("partly" if any(cond) else "does not replicate")
OUT["B1"] = b1; print("B1", {t: round(b1["per_t"][str(t)]["image_auc"], 3) for t in T}, signs, round(w["mean_bacc"], 3), b1["verdict"], flush=True)

# ---------------- B2
b2 = {"per_t": {}}; OOF = {}
for t in T:
    key = "templ" if t == 15 else f"templ_t{t}"
    X = rc.feats(rr, key, lambda r, t=t: rc.render(rc.load(r), "templ", t))
    w, oofs = rc.within(X, rr); b2["per_t"][str(t)] = w; OOF[f"templ{t}"] = oofs
    print("B2 t", t, round(w["mean_bacc"], 3), w["seed0_oof_CI"]["bacc"], flush=True)
m = [b2["per_t"][str(t)]["mean_bacc"] for t in T]; b2["range"] = [min(m), max(m)]; b2["width"] = max(m) - min(m)
b2["verdict"] = "replicates" if b2["width"] <= 0.05 else ("partly" if b2["width"] <= 0.10 else "does not replicate")
OUT["B2"] = b2; rc.save_json("step_B.json", OUT)

# ---------------- B3
cl = np.array(sorted(set(c))); clr = {k: R1[c == k].mean() for k in cl}; cly = {k: y[c == k][0] for k in cl}
keep = []
for lab in (0, 1):
    ks = sorted([k for k in cl if cly[k] == lab], key=lambda k: clr[k]); keep += ks[:math.ceil(len(ks) / 3)]
idx = [i for i, k in enumerate(c) if k in set(keep)]; sub = [rr[i] for i in idx]
Xt = rc.feats(rr, "templ", lambda r: rc.render(rc.load(r), "templ", 15))[idx]
w3, _ = rc.within(Xt, sub)
OUT["B3"] = {"definition_R1": "share of template-mask pixels (t=15) within Chebyshev distance 2 of a drawing pixel (dark & blu>25); cluster mean",
             "definition_R2": "share of image pixels with dark & 15<blu<=25 (descriptor only)",
             "R1_all": {"median": float(np.median(R1)), "PD_mean": float(R1[y == 1].mean()), "HC_mean": float(R1[y == 0].mean())},
             "R2_all": {"median": float(np.median(R2)), "PD_mean": float(R2[y == 1].mean()), "HC_mean": float(R2[y == 0].mean())},
             "subset": rc.desc(sub), "subset_R1_max": float(max(clr[k] for k in keep)), "within_lowest_third": w3}
ci = w3["seed0_oof_CI"]["bacc"]
OUT["B3"]["verdict"] = "replicates" if (w3["mean_bacc"] >= 0.75 and ci[0] > 0.5) else ("partly" if ci[0] > 0.5 else "does not replicate")
print("B3", rc.desc(sub), round(w3["mean_bacc"], 3), ci, OUT["B3"]["verdict"], flush=True); rc.save_json("step_B.json", OUT)

# ---------------- B4
Xd = rc.feats(rr, "draw", lambda r: rc.render(rc.load(r), "draw"))
Xb = rc.feats(rr, "draw_bbox", lambda r: rc.bbox_fit(rc.render(rc.load(r), "draw")))
wd, od = rc.within(Xd, rr); wb, ob = rc.within(Xb, rr)
pd0 = rc.paired(y, c, od[0], ob[0]); per = [wd["per_seed"][i] - wb["per_seed"][i] for i in range(5)]
OUT["B4"] = {"drawing_in_place": wd, "drawing_bbox": wb, "paired_inplace_minus_bbox_seed0": pd0,
             "per_seed_mean_diff": float(np.mean(per)), "per_seed_diff_SD": float(np.std(per, ddof=1))}
inc0 = pd0["CI"][0] <= 0 <= pd0["CI"][1]; small = abs(pd0["point"]) <= 0.05
OUT["B4"]["verdict"] = "replicates" if (inc0 and small) else ("does not replicate" if (not inc0 and not small) else "partly")
print("B4", round(wd["mean_bacc"], 3), round(wb["mean_bacc"], 3), pd0, OUT["B4"]["verdict"], flush=True); rc.save_json("step_B.json", OUT)

# ---------------- B5
def hand(r):
    a = np.asarray(rc.load(r).resize((512, 512), Image.BICUBIC)).astype(int); lum, blu = rc.lum_blu(a); dark = lum < 150
    ink = dark & (blu > 25); tm = dark & (np.abs(blu) <= 15)
    sw = 2 * float(np.median(ndimage.distance_transform_edt(ink)[ink])) if ink.any() else 0.0
    dg = ndimage.distance_transform_edt(~tm)[ink] if (ink.any() and tm.any()) else np.array([0.0])
    lab, n = ndimage.label(ink, structure=np.ones((3, 3), int)); sizes = np.bincount(lab.ravel())[1:] if n else np.array([])
    return [ink.mean(), tm.mean(), lum.mean(), lum.std(), sw, float(dg.mean()), float(np.percentile(dg, 90)), int((sizes >= 5).sum())]
XH = np.array([hand(r) for r in rr], float)
wh, oh = rc.within(XH, rr); Xf = rc.feats(rr, "rgb", rc.load); wf, of = rc.within(Xf, rr)
pf = rc.paired(y, c, of[0], oh[0])
OUT["B5"] = {"features": ["ink_frac", "templ_frac", "lum_mean", "lum_sd", "stroke_width_2xmedianEDT", "ink_to_guide_mean", "ink_to_guide_p90", "n_ink_components_ge5px"],
             "computed_at": "512x512 bicubic resize of the original", "handcrafted": wh, "full_image_resnet18": wf, "paired_full_minus_handcrafted_seed0": pf}
OUT["B5"]["verdict"] = "replicates" if pf["CI"][0] > 0 else "does not replicate"
print("B5", round(wh["mean_bacc"], 3), round(wf["mean_bacc"], 3), pf, OUT["B5"]["verdict"], flush=True)
cw = rc.save_json("step_B.json", OUT); print("DONE convergence_warnings", cw)
