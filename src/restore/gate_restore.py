"""Restore-stage copy of the integrity gate: identical checks; writes OUT_DIR/restore/gate_<TAG>.json and OUT_DIR/restore/clusters.csv,
and checks that this clusters.csv equals OUT_DIR/clusters.csv (written by ../gate.py) row for row.
On failure writes OUT_DIR/restore/GATE_FAILED.md and exits 1. Paths come from ../config.py.
Istanbul images (DATA_DIR/istanbul_rendered/{control,parkinson}/*.png) are optional and are not distributed or rendered by this release.
The comparison with the earlier cluster definition (00b_crossdup.json) runs only if DATA_DIR/00b_crossdup.json exists; that file is not distributed.
SHA-256 of every file, cross-dataset hash comparison, identity clusters.

Identity cluster = connected component of the graph whose nodes are (dataset, parsed subject ID)
and whose edges join two nodes that share at least one byte-identical file (same SHA-256).
This is the definition used by ../gate.py, recomputed here from file bytes.

Run from src/:  python restore/gate_restore.py [TAG]
"""
import os, re, sys, csv, glob, json, hashlib, collections, datetime
TAG = sys.argv[1] if len(sys.argv) > 1 else "start"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src/, for config.py
from config import DATA_DIR, OUT_DIR
RAW = DATA_DIR
OUT = os.path.join(OUT_DIR, "restore"); os.makedirs(OUT, exist_ok=True)
PK = os.path.join(RAW, "ParkD_mirror", "Parkinsons_image_classification-master", "data")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def clean(fs): return sorted(f for f in fs if "__MACOSX" not in f and not os.path.basename(f).startswith("._"))

files = []   # dict(dataset, path, label, sid)
for f in clean(glob.glob(os.path.join(RAW, "HandPD", "SpiralControl", "*.jpg"))):
    files.append(dict(dataset="HandPD", path=f, label=0, sid="C" + re.match(r"(\d+)-", os.path.basename(f)).group(1)))
for f in clean(glob.glob(os.path.join(RAW, "HandPD", "SpiralPatients", "*.jpg"))):
    files.append(dict(dataset="HandPD", path=f, label=1, sid="P" + re.match(r"(\d+)-", os.path.basename(f)).group(1)))
for f in clean(glob.glob(os.path.join(RAW, "NH_healthy", "HealthySpiral", "*.jpg"))):
    files.append(dict(dataset="NewHandPD", path=f, label=0, sid=re.search(r"([HP]\d+)", os.path.basename(f)).group(1)))
for f in clean(glob.glob(os.path.join(RAW, "NH_patient", "PatientSpiral", "*.jpg"))):
    files.append(dict(dataset="NewHandPD", path=f, label=1, sid=re.search(r"([HP]\d+)", os.path.basename(f)).group(1)))
for sub in ("spiral", os.path.join("drawings", "spiral")):          # spirals only (204 files expected)
    for cls, lab in (("healthy", 0), ("parkinson", 1)):
        for f in clean(glob.glob(os.path.join(PK, sub, "*", cls, "*.png"))):
            files.append(dict(dataset="ParkD", path=f, label=lab, sid=re.search(r"V\d+[A-Z]{2}", os.path.basename(f)).group(0),
                              copy="drawings" if "drawings" in sub else "spiral"))
for cls, lab in (("control", 0), ("parkinson", 1)):
    for f in clean(glob.glob(os.path.join(DATA_DIR, "istanbul_rendered", cls, "*.png"))):
        files.append(dict(dataset="Istanbul", path=f, label=lab, sid=os.path.splitext(os.path.basename(f))[0]))
for r in files:
    r["sha256"] = sha(r["path"]); r["rel"] = os.path.relpath(r["path"], DATA_DIR).replace("\\", "/")

# ---- per-dataset report
rep = {}
for ds in ("HandPD", "NewHandPD", "ParkD", "Istanbul"):
    s = [r for r in files if r["dataset"] == ds]
    rep[ds] = {"files": len(s), "unique_hashes": len({r["sha256"] for r in s}), "subject_ids": len({r["sid"] for r in s}),
               "label_consistent_per_id": all(len({x["label"] for x in s if x["sid"] == i}) == 1 for i in {r["sid"] for r in s})}

# ---- pairwise hash overlap
H = {ds: {r["sha256"] for r in files if r["dataset"] == ds} for ds in rep}
pairs = {}
for i, a in enumerate(rep):
    for b in list(rep)[i + 1:]:
        pairs[f"{a}|{b}"] = len(H[a] & H[b])

# ---- identity clusters (union-find on dataset:sid nodes sharing a hash)
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
byhash = collections.defaultdict(list)
for r in files:
    n = f"{r['dataset']}:{r['sid']}"; find(n); byhash[r["sha256"]].append(n)
for ns in byhash.values():
    for n in ns[1:]:
        ra, rb = find(ns[0]), find(n)
        if ra != rb: par[rb] = ra
comp = collections.defaultdict(list)
for n in list(par): comp[find(n)].append(n)
cid = {}
for k, ns in enumerate(sorted(comp.values(), key=lambda v: sorted(v)[0])):
    for n in ns: cid[n] = f"K{k:04d}"
for r in files: r["cluster"] = cid[f"{r['dataset']}:{r['sid']}"]
# label consistency within clusters
lab_ok = all(len({r["label"] for r in files if r["cluster"] == c}) == 1 for c in set(cid.values()))

# ---- derived checks
nh = [r for r in files if r["dataset"] == "NewHandPD"]
nh_in_h = [r for r in nh if r["sha256"] in H["HandPD"]]
nh_ids_all_in_h = sorted(i for i in {r["sid"] for r in nh} if all(x["sha256"] in H["HandPD"] for x in nh if x["sid"] == i))
nh_ids_part = sorted(i for i in {r["sid"] for r in nh} if 0 < sum(x["sha256"] in H["HandPD"] for x in nh if x["sid"] == i) < 4)
sp = [r for r in files if r["dataset"] in ("HandPD", "NewHandPD")]
sp_hash = {r["sha256"] for r in sp}
sp_clusters = {r["cluster"] for r in sp}
pk = [r for r in files if r["dataset"] == "ParkD"]
nh_pd_ids_in_h = sorted(i for i in nh_ids_all_in_h if [x for x in nh if x["sid"] == i][0]["label"] == 1)
internal = sorted({tuple(sorted({x["sid"] for x in nh if x["sha256"] == h})) for h in {r["sha256"] for r in nh}
                   if len({x["sid"] for x in nh if x["sha256"] == h}) > 1})
checks = {
    "NH_images_identical_to_HandPD": (len(nh_in_h), 144),
    "NH_IDs_all_images_identical_to_HandPD": (len(nh_ids_all_in_h), 36),
    "NH_IDs_partially_identical": (len(nh_ids_part), 0),
    "SP_clean_unique_images": (len(sp_hash), 488),
    "SP_clean_clusters": (len(sp_clusters), 122),
    "ParkD_files": (len(pk), 204),
    "ParkD_unique_images": (len({r["sha256"] for r in pk}), 102),
    "labels_consistent_within_clusters": (lab_ok, True),
    "no_hash_shared_between_SP_and_ParkD_or_Istanbul": (pairs["HandPD|ParkD"] + pairs["NewHandPD|ParkD"] + pairs["HandPD|Istanbul"] + pairs["NewHandPD|Istanbul"] + pairs["ParkD|Istanbul"], 0),
}
# ---- agreement with the earlier cluster definition (00b_crossdup.json, read-only)
new_multi = sorted(sorted(ns) for ns in comp.values() if len(ns) > 1 and all(n.split(":")[0] in ("HandPD", "NewHandPD") for n in ns))
OLD = os.path.join(DATA_DIR, "00b_crossdup.json")
if os.path.exists(OLD):
    old = json.load(open(OLD))
    old_multi = sorted(sorted(c) for c in old["pooled_SaoPaulo"]["multi_id_clusters"])
    checks["clusters_agree_with_00b_crossdup"] = (new_multi == old_multi, True)
    checks["old_SP_clusters_count_agrees"] = (old["pooled_SaoPaulo"]["identity_clusters"], len(sp_clusters))
else: print("00b_crossdup.json not found in DATA_DIR: comparison with the earlier cluster definition skipped")
checks["ParkD_clusters_equal_codes"] = (len({r["cluster"] for r in pk}), len({r["sid"] for r in pk}))
failed = {k: v for k, v in checks.items() if v[0] != v[1]}

out = {"run": datetime.datetime.now().isoformat(timespec="seconds"), "per_dataset": rep, "pairwise_shared_hashes": pairs,
       "checks": {k: {"observed": v[0], "expected": v[1], "pass": v[0] == v[1]} for k, v in checks.items()},
       "NH_IDs_identical_to_HandPD": nh_ids_all_in_h, "NH_PD_IDs_identical_to_HandPD": len(nh_pd_ids_in_h),
       "NH_internal_duplicate_ID_groups": internal,
       "n_clusters_total": len(set(cid.values())), "multi_id_clusters": new_multi,
       "passed": not failed}
json.dump(out, open(os.path.join(OUT, f"gate_{TAG}.json"), "w"), indent=1)
with open(os.path.join(OUT, "clusters.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["file", "sha256", "cluster_id", "dataset", "parsed_id", "label", "parkd_copy"])
    for r in files: w.writerow([r["rel"], r["sha256"], r["cluster"], r["dataset"], r["sid"], r["label"], r.get("copy", "")])
old_rows = list(csv.reader(open(os.path.join(OUT_DIR, "clusters.csv"))))
new_rows = list(csv.reader(open(os.path.join(OUT, "clusters.csv"))))
same = old_rows == new_rows
out["checks"]["clusters_csv_identical_to_05"] = {"observed": same, "expected": True, "pass": same}
if not same: failed["clusters_csv_identical_to_05"] = (same, True)
out["passed"] = not failed
json.dump(out, open(os.path.join(OUT, f"gate_{TAG}.json"), "w"), indent=1)
for k, v in out["checks"].items(): print(f"{'PASS' if v['pass'] else 'FAIL'}  {k}: observed {v['observed']} expected {v['expected']}")
print("per dataset:", json.dumps(rep)); print("pairwise shared hashes:", pairs)
if failed:
    with open(os.path.join(OUT, "GATE_FAILED.md"), "w") as fh:
        fh.write(f"# GATE FAILED ({out['run']})\n\n" + "\n".join(f"- {k}: observed {v[0]}, expected {v[1]}" for k, v in failed.items()) + "\n")
    print("GATE FAILED"); sys.exit(1)
print("GATE PASSED")
