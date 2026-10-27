"""P6 hand-crafted features: within SP_clean, SP_clean<->ParkD transfer, vs ResNet-18 A3/R3; old B5 within SP. Spec: PREREG.md P6.
Output: results/P6_handcrafted.json"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from scipy import ndimage
import common as pc, pp, util, p6_features as hf
T = util.Timer("P6"); T.__enter__()
SP, P = pc.S("SP_clean"), pc.S("ParkD")
cp = os.path.join(pc.CACHE, "handcrafted_v1.npz")
if os.path.exists(cp): z = np.load(cp); XS, XP = z["XS"], z["XP"]
else:
    XS = np.array([hf.features(pc.render(pc.load(r), "draw")) for r in SP]); XP = np.array([hf.features(pp.binr(pc.load(r))) for r in P])
    np.savez(cp, XS=XS, XP=XP)
OUT = {"spec": "PREREG.md P6", "label": "descriptive", "features": hf.NAMES,
       "input": "SP_clean draw render / ParkD bin render -> bbox_fit 512 -> ink = grey < 128",
       "uncomputable_counts": {"SP_clean": {n: int(np.isnan(XS[:, j]).sum()) for j, n in enumerate(hf.NAMES)},
                               "ParkD": {n: int(np.isnan(XP[:, j]).sum()) for j, n in enumerate(hf.NAMES)}},
       "imputation": "training-set median (training split within CV; training dataset in transfer)"}
def imp(Xtr, *Xo):
    m = np.nanmedian(Xtr, 0); f = lambda X: np.where(np.isnan(X), m, X); return (f(Xtr),) + tuple(f(X) for X in Xo)
def fitter(a, b):
    m = np.nanmedian(a, 0); g = pc.fit(np.where(np.isnan(a), m, a), b); return lambda Z: g(np.where(np.isnan(Z), m, Z))
def within_imp(X, rr):
    y, c = pc.y_of(rr), pc.c_of(rr); per, oofs = [], []
    for s in pc.SEEDS:
        o, b = pc.cv_oof(X, y, c, s, fitter=fitter); per.append(b); oofs.append(o)
    w = {"n": pc.desc(rr), "mean_bacc": float(np.mean(per)), "seed_SD": float(np.std(per, ddof=1)), "per_seed": per,
         "seed0_oof": pc.met(y, oofs[0]), "seed0_oof_CI": pc.boot(y, c, lambda i: pc.met(y[i], oofs[0][i]))}
    w.update(pp.seedpooled_ci(y, c, oofs)); return w, oofs
w, oofS = within_imp(XS, SP); OUT["within_SP_clean"] = w
print("within SP hand", round(w["mean_bacc"], 3), np.round(w["seed_pooled_CI"]["bacc"], 3), flush=True)
wP, oofP = within_imp(XP, P); OUT["within_ParkD"] = wP
# transfer
a, b = imp(XS, XP); d, sh = pp.cell(a, SP, b, P, "hand-crafted SP_clean draw -> ParkD bin", src_oof=oofS[0]); OUT["SP_clean->ParkD"] = d
a2, b2 = imp(XP, XS); d2, sh2 = pp.cell(a2, P, b2, SP, "hand-crafted ParkD bin -> SP_clean draw", src_oof=oofP[0]); OUT["ParkD->SP_clean"] = d2
print("SP->P", round(d["point"]["bacc"], 3), np.round(d["CI"]["bacc"], 3), round(d["point"]["auc"], 3), "| P->SP", round(d2["point"]["bacc"], 3), np.round(d2["CI"]["bacc"], 3), round(d2["point"]["auc"], 3), d2["reading"], flush=True)
# ResNet-18 comparators (A3, R3), paired on identical rows
Fd = pc.feats(SP, "draw", lambda r: pc.render(pc.load(r), "draw")); Fb = pc.feats(P, "bin", lambda r: pp.binr(pc.load(r)))
_, sA3 = pc.transfer(Fd, SP, Fb, P); _, sR3 = pc.transfer(Fb, P, Fd, SP)
yP, cP, yS, cS = pc.y_of(P), pc.c_of(P), pc.y_of(SP), pc.c_of(SP)
OUT["vs_resnet18"] = {"A3_SP_clean->ParkD": pc.met(yP, sA3), "R3_ParkD->SP_clean": pc.met(yS, sR3),
                      "hand_minus_A3": {"bacc": pc.paired(yP, cP, sh, sA3, "bacc"), "auc": pc.paired(yP, cP, sh, sA3, "auc")},
                      "hand_minus_R3": {"bacc": pc.paired(yS, cS, sh2, sR3, "bacc"), "auc": pc.paired(yS, cS, sh2, sR3, "auc")}}
print("vs A3", OUT["vs_resnet18"]["hand_minus_A3"]["bacc"], flush=True)
# old B5 hand-crafted set (8 features, earlier restore run)
def hand(r):
    a = np.asarray(pc.load(r).resize((512, 512), Image.BICUBIC)).astype(int); lum, blu = pc.lum_blu(a); dark = lum < 150
    ink = dark & (blu > 25); tm = dark & (np.abs(blu) <= 15)
    sw = 2 * float(np.median(ndimage.distance_transform_edt(ink)[ink])) if ink.any() else 0.0
    dg = ndimage.distance_transform_edt(~tm)[ink] if (ink.any() and tm.any()) else np.array([0.0])
    lab, n = ndimage.label(ink, structure=np.ones((3, 3), int)); sizes = np.bincount(lab.ravel())[1:] if n else np.array([])
    return [ink.mean(), tm.mean(), lum.mean(), lum.std(), sw, float(dg.mean()), float(np.percentile(dg, 90)), int((sizes >= 5).sum())]
XB = np.array([hand(r) for r in SP], float); wb, _ = pp.within_full(XB, SP)
OUT["old_B5_within_SP_clean"] = {"label": "includes site-specific guide features, not transferable", **wb}
print("B5", round(wb["mean_bacc"], 3), np.round(wb["seed_pooled_CI"]["bacc"], 3))
cw = pc.save_json("P6_handcrafted.json", OUT); print("CW", cw); T.__exit__(None, None, None)
