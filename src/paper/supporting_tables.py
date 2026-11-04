"""S1-S7 Tables of the PLOS ONE manuscript with paper dataset names, alignment arms (S3), synthetic-ladder levels (S5) and the DANN repeat run (S4).
Usage: python supporting_tables.py SUPP_IN RESULTS_DIR ALIGN_JSON TASK1_JSON OUT_DIR
SUPP_IN holds the run-10 S1..S7 CSVs; RESULTS_DIR holds Q7_dann_rerun.json."""
import sys, os, json, pandas as pd
SUPP, RES, ALIGN, TASK1, OUT = sys.argv[1:6]; os.makedirs(OUT, exist_ok=True)
REN = [("SP_clean", "SP"), ("NH_ddp", "NH"), ("NH_new", "NH-unique"), ("HandPD_unseen", "HandPD-unseen")]
def rn(x):
    if isinstance(x, str):
        for a, b in REN: x = x.replace(a, b)
    return x
T = {}
for i in range(1, 8):
    df = pd.read_csv(os.path.join(SUPP, f"S{i}_Table.csv")).map(rn); df.columns = [rn(c) for c in df.columns]; T[i] = df
a = json.load(open(ALIGN)); rows = []
for dname, dd in a["directions"].items():
    for arm, v in dd.items():
        if not isinstance(v, dict) or "metrics" not in v:
            rows.append({"section": "alignment", "cell": rn(f"{dname} {arm}"), "note": str(v)[:200]}); continue
        r = {"section": "alignment", "cell": rn(f"{dname} {arm}"), "source_json": f"analysis/align/results/align.json directions/{dname}/{arm}", "train_op": v.get("train_op"), "test_op": v.get("test_op")}
        for m in ("bacc", "auc", "sens", "spec", "ece"):
            r[m] = v["metrics"][m]; r[m + "_CI_lo"], r[m + "_CI_hi"] = v["CI"][m]
        if "vs_baseline" in v:
            for m in ("bacc", "auc"):
                r["delta_" + m + "_vs_baseline"] = v["vs_baseline"][m]["point"]; r["delta_" + m + "_CI_lo"], r["delta_" + m + "_CI_hi"] = v["vs_baseline"][m]["CI"]
        rows.append(r)
T[3] = pd.concat([T[3], pd.DataFrame(rows)], ignore_index=True)
t = json.load(open(TASK1)); lv = []
for lad, pts in t["points"].items():
    for i, p in enumerate(pts):
        lv.append({"ladder": lad, "level": i, "shift_strength": p["a"], "separability_bacc": p["sep_bacc"], "bacc_seed0": p["seed0"]["bacc"], "auc_seed0": p["seed0"]["auc"], "sens_seed0": p["seed0"]["sens"], "spec_seed0": p["seed0"].get("spec"), "bacc_mean_seeds": p["bacc_mean_seeds"], "auc_mean_seeds": p["auc_mean_seeds"], "source_json": f"analysis/rebuild/task1_converged/01_dose_response.json points/{lad}[{i}]"})
T[5] = pd.concat([T[5], pd.DataFrame(lv)], ignore_index=True)
d = json.load(open(os.path.join(RES, "Q7_dann_rerun.json"))); rr = []
for dn, dd in d["directions"].items():
    for arm, v in dd.items():
        if not isinstance(v, dict): continue
        for k, vv in v.items():
            if isinstance(vv, dict) and "original" in vv:
                o, r = vv["original"], vv["rerun"]
                if isinstance(o, list):
                    for i, (x, y) in enumerate(zip(o, r)): rr.append({"source_json": "plos/results/Q7_dann_rerun.json", "direction": rn(dn), "arm": arm, "quantity": f"{k}[{i}]", "original_run": x, "repeat_run": y})
                elif isinstance(o, dict): rr.append({"source_json": "plos/results/Q7_dann_rerun.json", "direction": rn(dn), "arm": arm, "quantity": k, "original_run": json.dumps(o), "repeat_run": json.dumps(r)})
                else: rr.append({"source_json": "plos/results/Q7_dann_rerun.json", "direction": rn(dn), "arm": arm, "quantity": k, "original_run": o, "repeat_run": r})
T[4] = pd.concat([T[4], pd.DataFrame(rr)], ignore_index=True)
with pd.ExcelWriter(os.path.join(OUT, "Supporting_Tables_S1-S7.xlsx")) as w:
    for i, df in T.items():
        df.to_csv(os.path.join(OUT, f"S{i}_Table.csv"), index=False); df.to_excel(w, sheet_name=f"S{i}_Table", index=False)
print({i: len(df) for i, df in T.items()})

