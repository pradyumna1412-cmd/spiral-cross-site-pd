"""Steps C (EfficientNet-B0 replication) and D (subject-halves separability). Spec: PREREG.md Steps C, D. Outputs: results/step_C.json, results/step_D.json"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rc
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score

VAR = {"rgb": rc.load, "draw": lambda r: rc.render(rc.load(r), "draw"), "templ": lambda r: rc.render(rc.load(r), "templ", 15),
       "draw_bbox": lambda r: rc.bbox_fit(rc.render(rc.load(r), "draw"))}
def X(name, bb, var="rgb", hc=False): rr = rc.S(name, hc); return rc.feats(rr, var, VAR[var], bb), rr
C = {"spec": "PREREG.md Step C"}
for bb in ("resnet18", "effb0"):
    R = {"within": {}, "transfer": {}, "separability": {}, "template": {}}
    for nm in ("HandPD", "NH_ddp", "ParkD", "SP_clean"):
        Xs, rr = X(nm, bb); R["within"][nm], _ = rc.within(Xs, rr)
    for key, a, b in (("H->P", "HandPD", "ParkD"), ("P->H", "ParkD", "HandPD"), ("NH_ddp->P", "NH_ddp", "ParkD"), ("NH_ddp->HandPD_unseen", "NH_ddp", "HandPD_unseen"),
                      ("SP_clean->P", "SP_clean", "ParkD"), ("P->SP_clean", "ParkD", "SP_clean")):
        (Xa, ra), (Xb, rb) = X(a, bb), X(b, bb); R["transfer"][key], _ = rc.transfer(Xa, ra, Xb, rb)
    for key, a, b, hc in (("SP_clean_vs_ParkD", "SP_clean", "ParkD", False), ("SP_clean_vs_ParkD_controls", "SP_clean", "ParkD", True),
                          ("HandPD_vs_NH_new", "HandPD", "NH_new", False), ("HandPD_vs_NH_new_controls", "HandPD", "NH_new", True)):
        (Xa, ra), (Xb, rb) = X(a, bb, hc=hc), X(b, bb, hc=hc); R["separability"][key] = rc.sep(Xa, ra, Xb, rb)
    rr = rc.S("SP_clean"); y, c = rc.y_of(rr), rc.c_of(rr); O = {}
    for v in VAR:
        Xs, _ = X("SP_clean", bb, v); R["template"][v], O[v] = rc.within(Xs, rr)
    R["paired"] = {"full-templ": rc.paired(y, c, O["rgb"][0], O["templ"][0]), "full-draw": rc.paired(y, c, O["rgb"][0], O["draw"][0]),
                   "templ-draw": rc.paired(y, c, O["templ"][0], O["draw"][0]), "inplace-bbox": rc.paired(y, c, O["draw"][0], O["draw_bbox"][0])}
    t = R["transfer"]["SP_clean->P"]["CI"]["bacc"]; w = R["within"]["SP_clean"]["seed0_oof_CI"]["bacc"]; P = R["paired"]
    R["tests"] = {"T1_collapse": t[1] < w[0], "T2_fingerprint": R["separability"]["SP_clean_vs_ParkD"]["mean"] >= 0.95,
                  "T3_templ_eq_draw": P["templ-draw"]["CI"][0] <= 0 <= P["templ-draw"]["CI"][1], "T4_full_gt_templ": P["full-templ"]["CI"][0] > 0,
                  "T5_bbox_small": (P["inplace-bbox"]["CI"][0] <= 0 <= P["inplace-bbox"]["CI"][1]) and abs(P["inplace-bbox"]["point"]) <= 0.05}
    C[bb] = R; print(bb, {k: round(v["mean_bacc"], 3) for k, v in R["within"].items()}, {k: round(v["point"]["bacc"], 3) for k, v in R["transfer"].items()}, R["tests"], flush=True)
    rc.save_json("step_C.json", C)
same = sum(C["resnet18"]["tests"][k] == C["effb0"]["tests"][k] for k in C["resnet18"]["tests"])
C["n_tests_same_outcome"] = int(same); C["verdict"] = "replicates" if same == 5 else ("partly" if same >= 3 else "does not replicate")
cw = rc.save_json("step_C.json", C); print("C verdict", C["verdict"], same, "warnings", cw, flush=True)

# ---------------- D
D = {"spec": "PREREG.md Step D", "datasets": {}}
for nm in ("HandPD", "NH_ddp", "ParkD", "SP_clean"):
    rr = rc.S(nm); Xs = rc.feats(rr, "rgb", rc.load); c, y = rc.c_of(rr), rc.y_of(rr); cl = np.array(sorted(set(c))); cy = np.array([y[c == k][0] for k in cl]); vals = []
    for k in range(20):
        rng = np.random.default_rng(k); A = set()
        for lab in (0, 1):
            ks = cl[cy == lab][rng.permutation((cy == lab).sum())]; A |= set(ks[: len(ks) // 2])
        s = np.array([0 if x in A else 1 for x in c]); fb = []
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xs, s, c):
            fb.append(balanced_accuracy_score(s[te], rc.fit(Xs[tr], s[tr])(Xs[te]) >= .5))
        vals.append(float(np.mean(fb)))
    D["datasets"][nm] = {"n": rc.desc(rr), "per_split": vals, "mean": float(np.mean(vals)), "min": float(min(vals)), "max": float(max(vals))}
    print("D", nm, round(np.mean(vals), 3), round(min(vals), 3), round(max(vals), 3), flush=True)
ms = [v["mean"] for v in D["datasets"].values()]; mx = [v["max"] for v in D["datasets"].values()]
D["verdict"] = "replicates" if (max(ms) <= 0.60 and max(mx) <= 0.70) else ("partly" if max(ms) <= 0.65 else "does not replicate")
cw = rc.save_json("step_D.json", D); print("D verdict", D["verdict"], "DONE warnings", cw)
