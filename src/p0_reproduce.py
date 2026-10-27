"""P0 reproduction from raw images (features recomputed): the ten anchor values of the paper. Run gate.py first.
Output: OUT_DIR/P0_reproduce.json. Exit 1 if any value differs from the expected 3-decimal value by more than 0.001."""
import sys, os
import common as pc
MK = {"rgb": pc.load, "templ": lambda r: pc.render(pc.load(r), "templ"), "draw": lambda r: pc.render(pc.load(r), "draw")}
def F(name, key="rgb"): rr = pc.S(name); return pc.feats(rr, key, MK[key]), rr
EXP = {"SP_clean->ParkD_bacc": 0.637, "SP_clean->ParkD_auc": 0.663, "ParkD->SP_clean_bacc": 0.390, "NH_ddp->ParkD_bacc": 0.696,
       "HandPD->ParkD_bacc": 0.559, "ParkD->HandPD_bacc": 0.592, "NH_ddp->HandPD_unseen_bacc": 0.864,
       "within_SP_clean_mean5": 0.910, "template_only_mean5": 0.836, "drawing_only_mean5": 0.828}
OBS = {}
for a, b in [("SP_clean", "ParkD"), ("ParkD", "SP_clean"), ("NH_ddp", "ParkD"), ("HandPD", "ParkD"), ("ParkD", "HandPD"), ("NH_ddp", "HandPD_unseen")]:
    Xa, ra = F(a); Xb, rb = F(b); d, _ = pc.transfer(Xa, ra, Xb, rb); OBS[f"{a}->{b}_bacc"] = d["point"]["bacc"]
    if a == "SP_clean": OBS[f"{a}->{b}_auc"] = d["point"]["auc"]
for key, nm in [("rgb", "within_SP_clean_mean5"), ("templ", "template_only_mean5"), ("draw", "drawing_only_mean5")]:
    X, rr = F("SP_clean", key); w, _ = pc.within(X, rr); OBS[nm] = w["mean_bacc"]
rows = {k: {"expected": EXP[k], "observed": OBS[k], "abs_diff_3dp": abs(round(OBS[k], 3) - EXP[k])} for k in EXP}
ok = all(v["abs_diff_3dp"] <= 0.001 + 1e-9 for v in rows.values())
pc.save_json("P0_reproduce.json", {"rows": rows, "all_within_0.001": ok})
for k, v in rows.items(): print(f"{k:30s} expected {v['expected']:.3f} observed {v['observed']:.4f}")
print("P0 REPRODUCED" if ok else "P0 MISMATCH", "convergence warnings", pc.CW[0]); sys.exit(0 if ok else 1)
