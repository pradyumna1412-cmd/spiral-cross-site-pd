"""Steps E1 (kinematic lane) and E2 (LUPI) - RECONSTRUCTIONS. Spec: the restore pre-registration Step E + addendum. Output: results/step_E12.json"""
import sys, os, re, io, zipfile, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import common as rc

E0 = json.load(open(os.path.join(rc.RES, "step_E0.json")))
KEPT = E0["kept_ids"]; members = E0["signal_members"]
IC = os.path.join(rc.DATA_DIR, "identity_checks")
ZZ = {z: zipfile.ZipFile(os.path.join(IC, z)) for z in ("HealthySignal.zip", "PatientSignal.zip")}
def kin_file(z, member):
    t = ZZ[z].read(member).decode("latin-1"); sr = float(re.search(r"<Samplerate>([\d.]+)<", t).group(1))
    d = np.array([[float(v) for v in l.split("\t")[:6]] for l in t.splitlines() if l and not l.startswith("#")])
    f = []
    for k in range(6):
        x = d[:, k]; f += [x.mean(), x.std(), x.max() - x.min(), np.abs(np.diff(x)).mean()]
    return f + [len(d) / sr]
KIN = {}
for i in KEPT:
    z = "HealthySignal.zip" if i.startswith("H") else "PatientSignal.zip"
    KIN[i] = np.mean([kin_file(z, m) for m in members[i].values()], axis=0)
GROUP = {i: ("P9+P10" if i in ("P9", "P10") else i) for i in KEPT}
LAB = {t["id"]: t["label"] for t in E0["table"]}
ids = np.array(KEPT); yid = np.array([LAB[i] for i in ids]); gid = np.array([GROUP[i] for i in ids]); Xk = np.array([KIN[i] for i in ids])
nh = [r for r in rc.ROWS if r["dataset"] == "NewHandPD" and r["parsed_id"] in set(KEPT)]
Xi = rc.feats(nh, "rgb", rc.load); yi = rc.y_of(nh); idimg = np.array([r["parsed_id"] for r in nh]); gimg = np.array([GROUP[i] for i in idimg])
SEEDS10 = list(range(10))
def gfolds(seed):
    gs = np.array(sorted(set(gid))); gy = np.array([yid[gid == g][0] for g in gs])
    return [(gs[a], gs[b]) for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(gs, gy)]
def idmet(p): return {"bacc": float(balanced_accuracy_score(yid, p >= .5)), "auc": float(roc_auc_score(yid, p))}
def idboot(fn): return rc.boot(yid, gid, fn)

# ---------------- E1
E1 = {"n_ids": len(ids), "n_PD": int(yid.sum()), "n_HC": int((1 - yid).sum()), "n_images": len(nh), "per_seed": []}
Q = {}
for s in SEEDS10:
    pk, pim = np.zeros(len(ids)), np.zeros(len(ids))
    for gtr, gte in gfolds(s):
        tr, te = np.isin(gid, gtr), np.isin(gid, gte)
        rf = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=s, n_jobs=-1).fit(Xk[tr], yid[tr]); pk[te] = rf.predict_proba(Xk[te])[:, 1]
        itr, ite = np.isin(gimg, gtr), np.isin(gimg, gte); f = rc.fit(Xi[itr], yi[itr]); pi = f(Xi[ite])
        for j in np.where(te)[0]: pim[j] = pi[idimg[ite] == ids[j]].mean()
    pf = (pk + pim) / 2; Q[s] = dict(zip(ids.tolist(), pk.tolist()))
    E1["per_seed"].append({"kin": idmet(pk), "img": idmet(pim), "fusion": idmet(pf)})
    if s == 0: P0 = (pk, pim, pf)
for lane, j in (("kin", 0), ("img", 1), ("fusion", 2)):
    v = [d[lane]["bacc"] for d in E1["per_seed"]]; a = [d[lane]["auc"] for d in E1["per_seed"]]
    E1[lane] = {"mean_bacc": float(np.mean(v)), "seed_SD": float(np.std(v, ddof=1)), "mean_auc": float(np.mean(a)),
                "seed0": idmet(P0[j]), "seed0_CI": idboot(lambda i, p=P0[j]: {"bacc": float(balanced_accuracy_score(yid[i], p[i] >= .5)), "auc": float(roc_auc_score(yid[i], p[i]))})}
better = P0[0] if E1["kin"]["seed0"]["bacc"] >= E1["img"]["seed0"]["bacc"] else P0[1]
E1["fusion_minus_better_lane_seed0"] = {"point": float(balanced_accuracy_score(yid, P0[2] >= .5) - balanced_accuracy_score(yid, better >= .5)),
    "CI": idboot(lambda i: {"d": balanced_accuracy_score(yid[i], P0[2][i] >= .5) - balanced_accuracy_score(yid[i], better[i] >= .5)})["d"]}
k = E1["kin"]["mean_bacc"]; E1["verdict_kinematics"] = "replicates" if k >= 0.80 else ("partly" if k >= 0.70 else "does not replicate")
up = E1["fusion"]["mean_bacc"] > max(E1["kin"]["mean_bacc"], E1["img"]["mean_bacc"]); ex = E1["fusion_minus_better_lane_seed0"]["CI"][0] > 0
E1["verdict_fusion"] = "replicates" if (up and ex) else ("partly" if up else "does not replicate")
print("E1", {l: round(E1[l]["mean_bacc"], 3) for l in ("kin", "img", "fusion")}, E1["verdict_kinematics"], E1["verdict_fusion"], flush=True)

# ---------------- E2
pk_rows = rc.S("ParkD"); Xt = rc.feats(pk_rows, "rgb", rc.load); yt, ct = rc.y_of(pk_rows), rc.c_of(pk_rows)
wcls = {c_: len(yi) / (2 * (yi == c_).sum()) for c_ in (0, 1)}; wc = np.array([wcls[v] for v in yi])
base_p = rc.fit(Xi, yi)(Xt)
def soft_fit(q_img):
    t = 0.5 * yi + 0.5 * q_img; Xd = np.vstack([Xi, Xi]); yd = np.r_[np.ones(len(yi)), np.zeros(len(yi))].astype(int)
    return rc.fit(Xd, yd, cw=None, sample_weight=np.r_[t * wc, (1 - t) * wc])(Xt)
def weight_fit(q_img):
    qt = np.where(yi == 1, q_img, 1 - q_img); return rc.fit(Xi, yi, cw=None, sample_weight=wc * qt)(Xt)
kin_sc = StandardScaler().fit(Xk); Kz = {i: v for i, v in zip(ids, kin_sc.transform(Xk))}
img_sc = StandardScaler().fit(Xi)
def pp_fit(kmap):
    Kimg = np.array([kmap[i] for i in idimg]); rg = Ridge(alpha=1.0).fit(img_sc.transform(Xi), Kimg)
    A = np.hstack([Xi, rg.predict(img_sc.transform(Xi))]); B = np.hstack([Xt, rg.predict(img_sc.transform(Xt))])
    return rc.fit(A, yi)(B)
def coral(Xs, Xtg):
    from scipy.linalg import sqrtm
    Cs = np.cov(Xs, rowvar=False) + np.eye(Xs.shape[1]); Ct = np.cov(Xtg, rowvar=False) + np.eye(Xtg.shape[1])
    W = np.real(np.linalg.inv(sqrtm(Ct)) @ sqrtm(Cs)); return (Xtg - Xtg.mean(0)) @ W + Xs.mean(0)
coral_p = rc.fit(Xi, yi)(coral(Xi, Xt))
E2 = {"source": {"ids": len(ids), "images": len(nh)}, "target": rc.desc(pk_rows), "baseline": rc.met(yt, base_p),
      "baseline_CI": rc.boot(yt, ct, lambda i: rc.met(yt[i], base_p[i])), "variants": {}, "SVM+": "not run: no SVM+ implementation available in the environment"}
VAR = {"distillation": soft_fit, "teacher_weighting": weight_fit}
res = {v: {"variant": [], "control": [], "effect": []} for v in list(VAR) + ["predict_privileged"]}; S0 = {}
for s in SEEDS10:
    q = Q[s]; rng = np.random.default_rng(s); perm = rng.permutation(len(ids)); qperm = {ids[j]: q[ids[perm[j]]] for j in range(len(ids))}
    qi, qpi = np.array([q[i] for i in idimg]), np.array([qperm[i] for i in idimg])
    kperm = {ids[j]: Kz[ids[perm[j]]] for j in range(len(ids))}
    outs = {"distillation": (soft_fit(qi), soft_fit(qpi)), "teacher_weighting": (weight_fit(qi), weight_fit(qpi)), "predict_privileged": (pp_fit(Kz), pp_fit(kperm))}
    for v, (pv, pc) in outs.items():
        bv, bc = balanced_accuracy_score(yt, pv >= .5), balanced_accuracy_score(yt, pc >= .5)
        res[v]["variant"].append(rc.met(yt, pv)); res[v]["control"].append(rc.met(yt, pc)); res[v]["effect"].append(float(bv - bc))
        if s == 0: S0[v] = (pv, pc)
for v in res:
    pv, pc = S0[v]; vb = [m["bacc"] for m in res[v]["variant"]]; cb = [m["bacc"] for m in res[v]["control"]]
    E2["variants"][v] = {"variant_mean_bacc": float(np.mean(vb)), "variant_seed_SD": float(np.std(vb, ddof=1)), "variant_mean_auc": float(np.mean([m["auc"] for m in res[v]["variant"]])),
                         "control_mean_bacc": float(np.mean(cb)), "control_seed_SD": float(np.std(cb, ddof=1)),
                         "effect_mean": float(np.mean(res[v]["effect"])), "effect_seed_SD": float(np.std(res[v]["effect"], ddof=1)),
                         "variant_seed0": rc.met(yt, pv), "variant_seed0_CI": rc.boot(yt, ct, lambda i: rc.met(yt[i], pv[i]))["bacc"],
                         "effect_seed0_paired": rc.paired(yt, ct, pv, pc, "bacc")}
    print("E2", v, round(np.mean(vb), 3), round(np.mean(cb), 3), E2["variants"][v]["effect_seed0_paired"], flush=True)
E2["CORAL"] = {"note": "no privileged component; reported as alignment effect vs baseline", "point": rc.met(yt, coral_p),
               "CI": rc.boot(yt, ct, lambda i: rc.met(yt[i], coral_p[i]))["bacc"], "delta_vs_baseline": rc.paired(yt, ct, coral_p, base_p, "bacc")}
E2["verdict"] = "does not replicate" if any(E2["variants"][v]["effect_seed0_paired"]["CI"][0] > 0 for v in E2["variants"]) else "replicates"
print("E2 baseline", round(E2["baseline"]["bacc"], 3), "CORAL", round(E2["CORAL"]["point"]["bacc"], 3), E2["verdict"], flush=True)
OUT = {"spec": "the restore pre-registration Step E (RECONSTRUCTION) + addendum", "E1": E1, "E2": E2, "teacher_q_per_seed": {str(s): Q[s] for s in SEEDS10},
       "kin_feature_names": [f"ch{k}_{n}" for k in range(6) for n in ("mean", "sd", "range", "masd")] + ["duration_s"]}
cw = rc.save_json("step_E12.json", OUT); print("DONE convergence_warnings", cw)
