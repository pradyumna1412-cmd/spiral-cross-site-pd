"""Step E3 (RECONSTRUCTION): fine-tuned arm, kept NewHandPD images -> ParkD_c. Recipe: ft.py; protocol defined in the restore-stage pre-registration (not included in this release). Output: results/step_E3.json"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import common as rc, ft

T0 = time.time()
E0 = json.load(open(os.path.join(rc.RES, "step_E0.json"))); E12 = json.load(open(os.path.join(rc.RES, "step_E12.json")))
KEPT = set(E0["kept_ids"])
src = [r for r in rc.ROWS if r["dataset"] == "NewHandPD" and r["parsed_id"] in KEPT]; tgt = rc.S("ParkD")
ys = rc.y_of(src); yt, ct = rc.y_of(tgt), rc.c_of(tgt); ids = [r["parsed_id"] for r in src]
def erase(im):
    a = np.asarray(im.convert("RGB")).copy(); lum, blu = rc.lum_blu(a); a[(lum < 150) & (np.abs(blu) <= 15)] = 255; return Image.fromarray(a)
tr_raw = [ft.prep_train(rc.load(r)) for r in src]; tr_er = [ft.prep_train(erase(rc.load(r))) for r in src]
te = [rc.load(r) for r in tgt]
base_p = rc.fit(rc.feats(src, "rgb", rc.load), ys)(rc.feats(tgt, "rgb", rc.load))     # E2 frozen baseline (deterministic)
P = {"a_no_teacher": [], "b_distillation": [], "c_template_erased": []}
for s in range(10):
    q = E12["teacher_q_per_seed"][str(s)]; soft = 0.5 * ys + 0.5 * np.array([q[i] for i in ids])
    P["a_no_teacher"].append(ft.predict(ft.train(tr_raw, ys, ys.astype(float), s), te))
    P["b_distillation"].append(ft.predict(ft.train(tr_raw, ys, soft, s), te))
    P["c_template_erased"].append(ft.predict(ft.train(tr_er, ys, ys.astype(float), s), te))
    print(s, {k: round(rc.met(yt, v[-1])["bacc"], 3) for k, v in P.items()}, f"{time.time()-T0:.0f}s", flush=True)
    np.savez(os.path.join(rc.RES, "step_E3_probs.npz"), **{k: np.array(v) for k, v in P.items()}, base=base_p)
OUT = {"spec": "Step E3 (RECONSTRUCTION); protocol defined in the restore-stage pre-registration (not included in this release); recipe in ft.py", "n_source_images": len(src), "n_source_ids": len(KEPT), "target": rc.desc(tgt),
       "frozen_baseline": rc.met(yt, base_p), "arms": {}, "effects": {}}
for k, v in P.items():
    b = [rc.met(yt, p)["bacc"] for p in v]; a = [rc.met(yt, p)["auc"] for p in v]
    OUT["arms"][k] = {"mean_bacc": float(np.mean(b)), "seed_SD": float(np.std(b, ddof=1)), "mean_auc": float(np.mean(a)), "auc_seed_SD": float(np.std(a, ddof=1)),
                      "per_seed_bacc": b, "seed0": rc.met(yt, v[0]), "seed0_CI": rc.boot(yt, ct, lambda i, p=v[0]: rc.met(yt[i], p[i]))}
from sklearn.metrics import balanced_accuracy_score as BA
for nm, x, y_ in (("b_minus_a_privilege", "b_distillation", "a_no_teacher"), ("c_minus_a_template_removed", "c_template_erased", "a_no_teacher")):
    d = [BA(yt, P[x][s] >= .5) - BA(yt, P[y_][s] >= .5) for s in range(10)]
    OUT["effects"][nm] = {"mean": float(np.mean(d)), "seed_SD": float(np.std(d, ddof=1)), "seed0_paired": rc.paired(yt, ct, P[x][0], P[y_][0])}
d = [BA(yt, P["a_no_teacher"][s] >= .5) - BA(yt, base_p >= .5) for s in range(10)]
OUT["effects"]["a_minus_frozen_baseline"] = {"mean": float(np.mean(d)), "seed_SD": float(np.std(d, ddof=1)), "seed0_paired": rc.paired(yt, ct, P["a_no_teacher"][0], base_p)}
E = OUT["effects"]
OUT["verdicts"] = {"finetuning_moves_transfer": "replicates" if (E["a_minus_frozen_baseline"]["mean"] > 0 and E["a_minus_frozen_baseline"]["seed0_paired"]["CI"][0] > 0) else "does not replicate",
                   "privilege_adds_nothing": "replicates" if E["b_minus_a_privilege"]["seed0_paired"]["CI"][0] <= 0 <= E["b_minus_a_privilege"]["seed0_paired"]["CI"][1] else "does not replicate",
                   "template_removal_hurts": "replicates" if E["c_minus_a_template_removed"]["seed0_paired"]["CI"][1] < 0 else "does not replicate"}
cw = rc.save_json("step_E3.json", OUT); print(json.dumps({"arms": {k: (round(v["mean_bacc"], 3), round(v["seed_SD"], 3)) for k, v in OUT["arms"].items()}, "effects": E, "verdicts": OUT["verdicts"]}, indent=1)); print("DONE warnings", cw)
