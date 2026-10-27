"""P3 seed-pooled CIs for the CV-based locked numbers (within-site, guide-region decomposition, rgb separabilities).
Spec: PREREG.md P3. Output: results/P3_seedpooled.json. (P4-P7 arms carry their own seed-pooled fields.)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as pc, pp, util
T = util.Timer("P3"); T.__enter__()
OUT = {"spec": "PREREG.md P3", "label": "descriptive", "within": {}, "decomposition": {}, "separability_rgb": {}}
for ds in ("HandPD", "NH_ddp", "ParkD", "SP_clean"):
    rr = pc.S(ds); w, _ = pp.within_full(pc.feats(rr, "rgb", pc.load), rr); OUT["within"][ds] = w
    print(ds, round(w["mean_bacc"], 3), "SD", round(w["seed_SD"], 3), "seed0", np.round(w["seed0_oof_CI"]["bacc"], 3), "pooled", round(w["seed_mean_pooled_oof"]["bacc"], 3), np.round(w["seed_pooled_CI"]["bacc"], 3), flush=True)
rr = pc.S("SP_clean"); y, c = pc.y_of(rr), pc.c_of(rr); O = {}
for key, mk in [("rgb", pc.load), ("draw", lambda r: pc.render(pc.load(r), "draw")), ("templ", lambda r: pc.render(pc.load(r), "templ"))]:
    w, O[key] = pp.within_full(pc.feats(rr, key, mk), rr); OUT["decomposition"][key] = w
    print("decomp", key, round(w["mean_bacc"], 3), np.round(w["seed_pooled_CI"]["bacc"], 3), flush=True)
for a, b in [("rgb", "templ"), ("rgb", "draw"), ("templ", "draw")]:
    d = pp.seedpooled_paired(y, c, O[a], O[b]); OUT["decomposition"][f"{a}-{b}"] = d
    print("paired", a, b, d["seed0_paired"]["bacc"], round(d["point_seed_mean"]["d_bacc"], 3), np.round(d["seed_pooled_CI"]["d_bacc"], 3), flush=True)
pc.save_json("P3_seedpooled.json", OUT)
F = lambda rr: pc.feats(rr, "rgb", pc.load)
for nm, a, b in [("HandPD_vs_NH_new", pc.S("HandPD"), pc.S("NH_new")), ("HandPD_HC_vs_NH_new_HC", pc.S("HandPD", True), pc.S("NH_new", True)),
                 ("SP_clean_vs_ParkD", pc.S("SP_clean"), pc.S("ParkD")), ("SP_clean_HC_vs_ParkD_HC", pc.S("SP_clean", True), pc.S("ParkD", True))]:
    s = pp.sep_full(F(a), a, F(b), b); OUT["separability_rgb"][nm] = s
    print("sep", nm, round(s["mean"], 3), np.round(s["seed0_CI"], 3), np.round(s["seed_pooled_CI"], 3), flush=True)
cw = pc.save_json("P3_seedpooled.json", OUT); print("CW", cw); T.__exit__(None, None, None)
