"""P1 dataset characterisation (descriptive). Spec: PREREG.md P1. Output: results/P1_characterisation.json, figures/S_examples.png"""
import sys, os, hashlib, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from scipy import ndimage
import common as pc, util
T = util.Timer("P1"); T.__enter__()
def stats(r):
    im = Image.open(r["path"]); w, h = im.size; mode = im.mode
    a = np.asarray(im.convert("RGB")).astype(float); lum, blu = pc.lum_blu(a); dark = lum < 150
    sw = 2 * float(np.median(ndimage.distance_transform_edt(dark)[dark])) if dark.any() else 0.0
    return {"w": w, "h": h, "mode": mode, "lum_mean": float(lum.mean()), "lum_sd": float(lum.std()), "dark_frac": float(dark.mean()),
            "blue_ink_frac": float((dark & (blu > 25)).mean()), "neutral_dark_frac": float((dark & (np.abs(blu) <= 15)).mean()), "stroke_width": sw}
NUM = ["w", "h", "lum_mean", "lum_sd", "dark_frac", "blue_ink_frac", "neutral_dark_frac", "stroke_width"]
OUT = {"label": "descriptive", "spec": "PREREG.md P1", "datasets": {}}; PER = {}
for ds in ("HandPD", "NH_ddp", "NH_new", "ParkD"):
    rr = pc.S(ds); st = [stats(r) for r in rr]; PER[ds] = st
    d = {"n": pc.desc(rr), "size_counts": dict(collections.Counter(f"{s['w']}x{s['h']}" for s in st).most_common()),
         "mode_counts": dict(collections.Counter(s["mode"] for s in st))}
    for k in NUM:
        v = np.array([s[k] for s in st]); d[k] = {"median": float(np.median(v)), "IQR": [float(np.percentile(v, 25)), float(np.percentile(v, 75))], "min": float(v.min()), "max": float(v.max())}
    for lab in (0, 1):
        v = np.array([s["dark_frac"] for s, r in zip(st, rr) if r["label"] == lab]); d[f"dark_frac_class{lab}_median"] = float(np.median(v))
    OUT["datasets"][ds] = d; print(ds, {k: round(d[k]["median"], 4) for k in NUM}, flush=True)
# ParkD extras
pk = pc.S("ParkD"); allpk = [r for r in pc.ROWS if r["dataset"] == "ParkD"]
codes = collections.defaultdict(lambda: {"images": 0, "label": None})
for r in pk: codes[r["parsed_id"]]["images"] += 1; codes[r["parsed_id"]]["label"] = r["label"]
OUT["ParkD_codes"] = {k: codes[k] for k in sorted(codes)}
OUT["ParkD_codes_summary"] = {"codes": len(codes), "PD_codes": sum(v["label"] == 1 for v in codes.values()), "HC_codes": sum(v["label"] == 0 for v in codes.values()),
                              "images_PD": sum(v["images"] for v in codes.values() if v["label"] == 1), "images_HC": sum(v["images"] for v in codes.values() if v["label"] == 0)}
def rel(f, copy): return f.replace("data/drawings/spiral/", "data/spiral/") if copy == "drawings" else f
sp = {r["file"]: r["sha256"] for r in allpk if r["parkd_copy"] == "spiral"}; dr = {rel(r["file"], "drawings"): r["sha256"] for r in allpk if r["parkd_copy"] == "drawings"}
same = [f for f in sp if f in dr and dr[f] == sp[f]]
OUT["ParkD_copies"] = {"spiral_files": len(sp), "drawings_spiral_files": len(dr), "matched_by_relative_name": sum(f in dr for f in sp),
                       "byte_identical_by_name": len(same), "all_identical": len(same) == len(sp) == len(dr),
                       "hash_sets_equal": set(sp.values()) == set(dr.values())}
OUT["ParkD_participants_statement"] = "The code count (28) cannot be reconciled with the 55 participants of Zham et al. 2017 from the release itself."
# guide-mark separability on ParkD (P5 rule): blue-ink and colour stats
pkst = PER["ParkD"]
OUT["ParkD_guide_marks"] = {"blue_ink_frac_max": max(s["blue_ink_frac"] for s in pkst), "images_with_any_blue_ink": sum(s["blue_ink_frac"] > 0 for s in pkst),
                            "dark_minus_neutral_frac_median": float(np.median([s["dark_frac"] - s["neutral_dark_frac"] for s in pkst]))}
# figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rng = np.random.default_rng(0); picks = []
for ds in ("HandPD", "NH_new", "ParkD"):
    for lab in (0, 1):
        rr = [r for r in pc.S(ds) if r["label"] == lab]; idx = rng.choice(len(rr), 3, replace=False)
        picks += [(ds, lab, rr[i]) for i in idx]
def binr(im):
    a = np.asarray(im.convert("RGB")).astype(int); lum, _ = pc.lum_blu(a); out = np.full(a.shape, 255, np.uint8); out[lum < 150] = 0; return Image.fromarray(out)
fig, ax = plt.subplots(len(picks), 4, figsize=(8, 2 * len(picks)))
for i, (ds, lab, r) in enumerate(picks):
    im = pc.load(r)
    for j, (nm, x) in enumerate([("raw", im), ("bin (dark)", binr(im)), ("draw (blue ink)", pc.render(im, "draw")), ("templ (neutral dark)", pc.render(im, "templ"))]):
        ax[i, j].imshow(x); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        if i == 0: ax[i, j].set_title(nm, fontsize=8)
    ax[i, 0].set_ylabel(f"{ds}\n{'PD' if lab else 'HC'} {r['parsed_id']}", fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(pc.FIG, "S_examples.png"), dpi=110)
OUT["S_examples"] = {"file": "figures/S_examples.png", "picked": [(ds, lab, r["file"]) for ds, lab, r in picks], "rng": "numpy default_rng(0), 3 per dataset x class"}
OUT["per_image"] = {ds: [{"file": r["file"], **s} for r, s in zip(pc.S(ds), PER[ds])] for ds in PER}
cw = pc.save_json("P1_characterisation.json", OUT); print(OUT["ParkD_codes_summary"], OUT["ParkD_copies"], OUT["ParkD_guide_marks"], "CW", cw)
T.__exit__(None, None, None)
