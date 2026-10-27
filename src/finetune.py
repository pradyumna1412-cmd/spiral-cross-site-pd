"""P7b fine-tuned ResNet-18, seeds 0-9, FT-base (= ft.py, imported read-only) and FT-aug (ft.py + extra augmentation).
SP_clean -> ParkD and ParkD -> SP_clean; last epoch, no target-based selection. Spec: PREREG.md P7(b). Output: results/P7b_finetune.json
Per-run test scores are cached in cache/ft_<arm>_<dir>_s<seed>.npy so the run can resume."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from torchvision import transforms
import common as pc, util
import ft  # fine-tune recipe
T0 = time.time(); DEV = "cuda" if torch.cuda.is_available() else "cpu"
TR_BASE = ft.TR
TR_AUG = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05)), transforms.RandomRotation(10, fill=255),
                             transforms.ColorJitter(0.4, 0.4, 0.4, 0.1), transforms.RandomGrayscale(p=0.5),
                             transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3), transforms.RandomAutocontrast(p=0.3),
                             transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=255), transforms.ToTensor(), ft.NORM])
SP, P = pc.S("SP_clean"), pc.S("ParkD")
IM = {}
def ims(rr, k):
    key = (id(rr), k)
    if key not in IM: IM[key] = [ft.prep_train(pc.load(r)) if k == "train" else pc.load(r) for r in rr]
    return IM[key]
DIRS = {"SP_clean->ParkD": (SP, P), "ParkD->SP_clean": (P, SP)}
SEEDS = list(range(10)); ORDER = [(s, arm, d) for s in SEEDS for d in DIRS for arm in ("FT-base", "FT-aug")]
TIMES = json.load(open(os.path.join(pc.RES, "ft_times.json"))) if os.path.exists(os.path.join(pc.RES, "ft_times.json")) else {}
def one(seed, arm, d):
    f = os.path.join(pc.CACHE, f"ft_{arm}_{d.replace('->', '_to_')}_s{seed}.npy")
    if os.path.exists(f): return np.load(f)
    a, b = DIRS[d]; ft.TR = TR_AUG if arm == "FT-aug" else TR_BASE; t = time.time()
    m = ft.train(ims(a, "train"), pc.y_of(a), pc.y_of(a).astype(float), seed, dev=DEV); p = ft.predict(m, ims(b, "test"), dev=DEV)
    ft.TR = TR_BASE; np.save(f, p); TIMES[f"{arm}|{d}|{seed}"] = time.time() - t
    json.dump(TIMES, open(os.path.join(pc.RES, "ft_times.json"), "w"), indent=1); del m; torch.cuda.empty_cache(); return p
# projection from seed 0 (all four runs)
for arm in ("FT-base", "FT-aug"):
    for d in DIRS: one(0, arm, d)
per_seed_time = sum(v for k, v in TIMES.items() if k.endswith("|0"))
util.timing("P7b_projection", per_seed_time * 10, per_seed_seconds_all_4_runs=per_seed_time, projected_total_hours=per_seed_time * 10 / 3600,
            epoch_seconds_SP_clean_FTbase=TIMES.get("FT-base|SP_clean->ParkD|0", 0) / ft.EPOCHS, device=DEV)
print("seed 0 done; projected total h", per_seed_time * 10 / 3600, flush=True)
def report(seeds):
    OUT = {"spec": "PREREG.md P7(b)", "label": "descriptive", "device": DEV, "seeds_completed": seeds, "recipe": "ft.py (FT-base); FT-aug adds ColorJitter(.4,.4,.4,.1), RandomGrayscale(.5), RandomApply(GaussianBlur(5,(.1,2)),.3), RandomAutocontrast(.3), RandomAffine(0, translate .05, scale (.9,1.1), fill 255)",
           "selection": "last epoch only; no target-based model selection", "directions": {}}
    for d, (a, b) in DIRS.items():
        y, c = pc.y_of(b), pc.c_of(b); _, frozen = pc.transfer(pc.feats(a, "rgb", pc.load), a, pc.feats(b, "rgb", pc.load), b); D = {}; AV = {}
        for arm in ("FT-base", "FT-aug"):
            sc = [one(s, arm, d) for s in seeds]; AV[arm] = np.mean(sc, 0); per = [pc.met(y, x) for x in sc]
            D[arm] = {"per_seed": per, "mean_bacc": float(np.mean([q["bacc"] for q in per])), "seed_SD_bacc": float(np.std([q["bacc"] for q in per], ddof=1)),
                      "mean_auc": float(np.mean([q["auc"] for q in per])), "seed_SD_auc": float(np.std([q["auc"] for q in per], ddof=1)),
                      "seed_averaged_scores": {"point": pc.met(y, AV[arm]), "CI": pc.boot(y, c, lambda i: pc.met(y[i], AV[arm][i]))},
                      "seconds_per_seed": [TIMES.get(f"{arm}|{d}|{s}") for s in seeds]}
        D["frozen_LR"] = pc.met(y, frozen)
        for x, z, zs in [("FT-aug", "frozen", frozen), ("FT-base", "frozen", frozen), ("FT-aug", "FT-base", AV["FT-base"])]:
            D[f"{x}-{z}"] = {"bacc": pc.paired(y, c, AV[x], zs, "bacc"), "auc": pc.paired(y, c, AV[x], zs, "auc")}
        OUT["directions"][d] = D
        print(d, {k: (round(D[k]["mean_bacc"], 3), round(D[k]["seed_SD_bacc"], 3), round(D[k]["seed_averaged_scores"]["point"]["bacc"], 3)) for k in ("FT-base", "FT-aug")}, D["FT-aug-frozen"]["bacc"], flush=True)
    return pc.save_json("P7b_finetune.json", OUT)
if per_seed_time * 10 / 3600 > 30:
    for s in range(1, 5):
        for arm, d in [(a_, d_) for d_ in DIRS for a_ in ("FT-base", "FT-aug")]: one(s, arm, d)
    report(list(range(5)))
for s in SEEDS:
    for arm, d in [(a_, d_) for d_ in DIRS for a_ in ("FT-base", "FT-aug")]: one(s, arm, d)
    print("seed", s, "done", round(time.time() - T0), "s", flush=True)
cw = report(SEEDS); util.timing("P7b", time.time() - T0, device=DEV); print("CW", cw)
