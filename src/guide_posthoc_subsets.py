"""POST HOC, NOT PRE-REGISTERED (descriptive): which Q2(a) geometry features carry the class signal? Same CV, imputation and CIs as Q2(a),
on feature subsets: image size only (width_px, height_px); mask shape only (the other 8); density only. Reads CACHE_DIR/q2_masks_geometry.npz
(written by guide_source.py). Output: results/Q2_posthoc_subsets.json (Q2_guide_source.json is not touched)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as pc, pp, util
T0 = time.time(); rr = pc.S("SP_clean"); y, c = pc.y_of(rr), pc.c_of(rr)
z = np.load(os.path.join(pc.CACHE, "q2_masks_geometry.npz")); G = z["G"]; assert list(z["sha"]) == [r["sha256"] for r in rr]
FEAT = ["centroid_x_frac", "centroid_y_frac", "bbox_w_frac", "bbox_h_frac", "bbox_aspect_w_over_h", "density_count_over_bbox_area",
        "orientation_deg", "width_px", "height_px", "stroke_width_2x_median_EDT"]
def imp_fit(Xtr, ytr):
    med = np.nanmedian(Xtr, axis=0); fill = lambda Z: np.where(np.isnan(Z), med, Z); f = pc.fit(fill(Xtr), ytr); return lambda Z: f(fill(Z))
def within_imp(X, yy, cc):
    per, oofs = [], []
    for s in pc.SEEDS:
        o, b = pc.cv_oof(X, yy, cc, s, fitter=imp_fit); per.append(b); oofs.append(o)
    d = {"mean_bacc_locked_def": float(np.mean(per)), "seed_SD": float(np.std(per, ddof=1))}; d.update(pp.seedpooled_ci(yy, cc, oofs)); return d
SUB = {"image_size_only": ["width_px", "height_px"], "mask_shape_only": [f for f in FEAT if f not in ("width_px", "height_px")],
       "density_only": ["density_count_over_bbox_area"], "stroke_width_only": ["stroke_width_2x_median_EDT"]}
OUT = {"label": "POST HOC, NOT PRE-REGISTERED; descriptive feature-subset split of Q2(a)", "subsets": {}}
hp = np.array([r["dataset"] == "HandPD" for r in rr])
for k, fs in SUB.items():
    X = G[:, [FEAT.index(f) for f in fs]]
    OUT["subsets"][k] = {"features": fs, "within_SP_clean": within_imp(X, y, c), "within_HandPD_only": within_imp(X[hp], y[hp], c[hp])}
    w = OUT["subsets"][k]; print(k, round(w["within_SP_clean"]["seed_mean_pooled_oof"]["bacc"], 3), np.round(w["within_SP_clean"]["seed_pooled_CI"]["bacc"], 3),
                                "HandPD", round(w["within_HandPD_only"]["seed_mean_pooled_oof"]["bacc"], 3), np.round(w["within_HandPD_only"]["seed_pooled_CI"]["bacc"], 3), flush=True)
util.timing("Q2_posthoc", time.time() - T0); print("CW", pc.save_json("Q2_posthoc_subsets.json", OUT))
