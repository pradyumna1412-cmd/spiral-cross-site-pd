"""Step G (RECONSTRUCTION, run last): fine-tuned template-only ResNet-18 on SP_clean, cluster CV, Grad-CAM guard. Spec: PREREG.md Step G.
Outputs: OUT_DIR/restore/step_G.json and step_G_maps_seed0.npz, FIG_DIR/G_overlay_*.png. Uses ../ft.py (fine-tuning recipe)."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src/, for config.py
import numpy as np
from PIL import Image
import rc, ft

T0 = time.time()
rr = rc.S("SP_clean"); y, c = rc.y_of(rr), rc.c_of(rr)
templ = [rc.render(rc.load(r), "templ", 15) for r in rr]; tr240 = [ft.prep_train(im) for im in templ]
OOF = {}; MAPS = None
for s in range(5):
    oof = np.zeros(len(rr)); maps = np.zeros((len(rr), 224, 224), np.float32) if s == 0 else None
    for trn, tst in rc.folds(y, c, s):
        m = ft.train([tr240[i] for i in trn], y[trn], y[trn].astype(float), s)
        oof[tst] = ft.predict(m, [templ[i] for i in tst])
        if s == 0: maps[tst] = ft.gradcam(m, [templ[i] for i in tst])
        del m
    OOF[s] = oof
    if s == 0: MAPS = maps
    print("seed", s, round(rc.met(y, oof)["bacc"], 3), f"{time.time()-T0:.0f}s", flush=True)
np.savez_compressed(os.path.join(rc.RES, "step_G_maps_seed0.npz"), maps=MAPS, oof=np.array([OOF[s] for s in range(5)]))
from sklearn.metrics import balanced_accuracy_score as BA
b = [float(BA(y, OOF[s] >= .5)) for s in range(5)]
OUT = {"spec": "PREREG.md Step G (RECONSTRUCTION)", "n": rc.desc(rr),
       "accuracy": {"mean_bacc": float(np.mean(b)), "seed_SD": float(np.std(b, ddof=1)), "per_seed": b, "seed0": rc.met(y, OOF[0]),
                    "seed0_CI": rc.boot(y, c, lambda i: rc.met(y[i], OOF[0][i])), "note": "pooled out-of-fold balanced accuracy per seed"}}
border = np.zeros((224, 224), bool); border[:10] = border[-10:] = True; border[:, :10] = border[:, -10:] = True
I, B_, G_, BG = [], [], [], []
for k, im in enumerate(templ):
    mk = np.asarray(im.convert("L").resize((224, 224))) < 128; cam = MAPS[k]
    inner = mk & ~border; bg = ~mk & ~border
    I.append(float(cam[inner].mean()) if inner.any() else np.nan); B_.append(float(cam[border].mean()))
    G_.append(float(cam[mk].mean()) if mk.any() else np.nan); BG.append(float(cam[bg].mean()))
I, B_, G_, BG = map(np.array, (I, B_, G_, BG)); hot = (G_ > BG).astype(float)
ci = lambda v: rc.boot(y, c, lambda i: {"m": float(np.nanmean(v[i]))})["m"]
OUT["guard"] = {"interior_template_mean": float(np.nanmean(I)), "interior_CI": ci(I), "border_mean": float(B_.mean()), "border_CI": ci(B_),
                "guide_mean": float(np.nanmean(G_)), "guide_CI": ci(G_), "background_mean": float(BG.mean()), "background_CI": ci(BG),
                "fraction_guide_hotter": float(hot.mean()), "fraction_CI": ci(hot), "n_images": len(templ)}
g = OUT["guard"]; a = g["interior_template_mean"] > g["border_mean"]; bb = g["guide_mean"] > g["background_mean"]; cc = g["fraction_guide_hotter"] >= 0.80
OUT["verdict"] = "replicates" if (a and bb and cc) else ("partly" if a else "does not replicate")
# overlays: first two PD and first two control images in sorted file order (pre-registered rule)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
order = sorted(range(len(rr)), key=lambda i: rr[i]["file"]); pick = [i for i in order if y[i] == 1][:2] + [i for i in order if y[i] == 0][:2]
for i in pick:
    fig, ax = plt.subplots(1, 2, figsize=(6, 3.2))
    ax[0].imshow(templ[i].resize((224, 224)), cmap="gray"); ax[0].set_title("template-only input", fontsize=8)
    ax[1].imshow(templ[i].resize((224, 224)), cmap="gray"); ax[1].imshow(MAPS[i], cmap="magma", alpha=0.5, vmin=0, vmax=1); ax[1].set_title(f"Grad-CAM (PD logit), p(PD)={OOF[0][i]:.2f}", fontsize=8)
    for a_ in ax: a_.axis("off")
    lab = "PD" if y[i] == 1 else "control"; nm = os.path.basename(rr[i]["file"]).replace(".jpg", "")
    fig.suptitle(f"{lab}: {nm} (RECONSTRUCTION, seed-0 held-out model)", fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(rc.FIG, f"G_overlay_{lab}_{nm}.png"), dpi=130); plt.close(fig)
OUT["overlays"] = [os.path.basename(rr[i]["file"]) for i in pick]
cw = rc.save_json("step_G.json", OUT); print(json.dumps({"accuracy": {k: OUT["accuracy"][k] for k in ("mean_bacc", "seed_SD")}, "guard": OUT["guard"], "verdict": OUT["verdict"]}, indent=1)); print("DONE warnings", cw)
