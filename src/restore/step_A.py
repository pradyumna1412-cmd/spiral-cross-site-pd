"""Step A (RECONSTRUCTION): fingerprint decomposition. Spec in PREREG.md (Step A). Output: results/step_A.json"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import rc

def lum_stats(im):
    a = np.asarray(im.convert("RGB"), np.float32); l = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return float(l.mean()), float(max(l.std(), 1e-3))
def op_colour(im): g = im.convert("L"); return Image.merge("RGB", [g, g, g])
def op_res(im):
    W, H = im.size; k = 256 / max(W, H)
    return im.resize((max(1, round(W * k)), max(1, round(H * k))), Image.BICUBIC).resize((W, H), Image.BICUBIC)
def op_int(im, tgt):
    mu, sd = lum_stats(im); a = np.asarray(im.convert("RGB"), np.float32)
    return Image.fromarray(np.clip((a - mu) * (tgt[1] / sd) + tgt[0], 0, 255).astype(np.uint8))
def op_guide(im, r):
    if r["dataset"] not in ("HandPD", "NewHandPD"): return im
    a = np.asarray(im.convert("RGB")).copy(); lum, blu = rc.lum_blu(a); a[(lum < 150) & (np.abs(blu) <= 15)] = 255
    return Image.fromarray(a)
def pre(r, chain):
    """Apply all operators of chain except intensity (which needs a pooled target)."""
    im = rc.load(r)
    if "g" in chain: im = op_guide(im, r)
    if "c" in chain: im = op_colour(im)
    if "r" in chain: im = op_res(im)
    return im
def target(rr, chain):
    st = np.array([lum_stats(pre(r, chain)) for r in rc._uniq(rr)]); return (float(st[:, 0].mean()), float(st[:, 1].mean()))
def X(rr, chain, tgt=None, tag=""):
    key = f"A_{chain}" + (f"_{tag}" if "i" in chain else "")
    if chain == "raw": return rc.feats(rr, "rgb", rc.load)
    mk = (lambda r: op_int(pre(r, chain), tgt)) if "i" in chain else (lambda r: pre(r, chain))
    return rc.feats(rr, key, mk)

OUT = {"spec": "PREREG.md Step A (RECONSTRUCTION)", "A1": {}, "A2": {}, "A3": {}, "intensity_targets": {}}
CHAINS = {"raw": "raw", "colour": "c", "resolution": "r", "intensity": "i", "guide_erased": "g", "c+r+i": "cri", "c+r+i+guide": "gcri"}
# ---------------- A1
for pname, a, b in (("SP_clean_vs_ParkD", "SP_clean", "ParkD"), ("HandPD_vs_NH_new", "HandPD", "NH_new")):
    ra, rb = rc.S(a), rc.S(b); OUT["A1"][pname] = {}
    for nm, ch in CHAINS.items():
        tg = None
        if "i" in ch:
            tg = target(ra + rb, ch); OUT["intensity_targets"][f"{pname}|{nm}"] = tg
        OUT["A1"][pname][nm] = rc.sep(X(ra, ch, tg, pname), ra, X(rb, ch, tg, pname), rb)
        print(pname, nm, round(OUT["A1"][pname][nm]["mean"], 3), OUT["A1"][pname][nm]["seed0_CI"], flush=True)
    rc.save_json("step_A.json", OUT)
# ---------------- A2
DIRS = [("H->P", "HandPD", "ParkD"), ("P->H", "ParkD", "HandPD"), ("NH_ddp->P", "NH_ddp", "ParkD"),
        ("SP_clean->P", "SP_clean", "ParkD"), ("P->SP_clean", "ParkD", "SP_clean"), ("NH_ddp->HandPD_unseen", "NH_ddp", "HandPD_unseen")]
for dname, a, b in DIRS:
    ra, rb = rc.S(a), rc.S(b); raw, praw = rc.transfer(X(ra, "raw"), ra, X(rb, "raw"), rb)
    y, c = rc.y_of(rb), rc.c_of(rb); OUT["A2"][dname] = {"raw": raw}
    for nm, ch in (("colour", "c"), ("resolution", "r"), ("intensity", "i"), ("guide_erased", "g")):
        tg = None
        if ch == "i":
            tg = target(ra + rb, "i"); OUT["intensity_targets"][f"{dname}|intensity"] = tg
        res, p = rc.transfer(X(ra, ch, tg, dname.replace(">", "")), ra, X(rb, ch, tg, dname.replace(">", "")), rb)
        OUT["A2"][dname][nm] = {"transfer": res, "delta_bacc_vs_raw": rc.paired(y, c, p, praw, "bacc"), "delta_auc_vs_raw": rc.paired(y, c, p, praw, "auc")}
        print(dname, nm, round(res["point"]["bacc"], 3), "delta", round(OUT["A2"][dname][nm]["delta_bacc_vs_raw"]["point"], 3), OUT["A2"][dname][nm]["delta_bacc_vs_raw"]["CI"], flush=True)
    rc.save_json("step_A.json", OUT)
# ---------------- A3 (audit summaries)
def axes(rr):
    col, inten, res = [], [], []
    for r in rr:
        im = rc.load(r); W, Hh = im.size; a = np.asarray(im.resize((128, 128)), np.float32)
        lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]; blu = (a[..., 2] - (a[..., 0] + a[..., 1]) / 2).mean()
        col.append([a[..., 0].mean(), a[..., 1].mean(), a[..., 2].mean(), blu, a[..., 0].std(), a[..., 1].std(), a[..., 2].std()])
        inten.append([lum.mean(), lum.std(), np.percentile(lum, 10), np.percentile(lum, 50), np.percentile(lum, 90), (lum < 128).mean()])
        res.append([float(W), float(Hh), W / max(Hh, 1), float(W * Hh)])
    return {"colour": np.array(col), "intensity": np.array(inten), "resolution": np.array(res)}
for pname, a, b in (("SP_clean_vs_ParkD", "SP_clean", "ParkD"), ("HandPD_vs_NH_new", "HandPD", "NH_new")):
    ra, rb = rc.S(a), rc.S(b); A_, B_ = axes(ra), axes(rb)
    OUT["A3"][pname] = {k: rc.sep(A_[k], ra, B_[k], rb) for k in A_}
    print(pname, {k: round(v["mean"], 3) for k, v in OUT["A3"][pname].items()}, flush=True)
cw = rc.save_json("step_A.json", OUT); print("DONE convergence_warnings", cw)
