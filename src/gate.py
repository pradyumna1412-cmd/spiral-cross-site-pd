"""Integrity gate: SHA-256 of every spiral file, identity clusters (connected components of (dataset, subject ID) nodes that share a
byte-identical file), expected counts. Writes OUT_DIR/clusters.csv (paths relative to DATA_DIR) and OUT_DIR/gate.json. Exit 1 on failure."""
import os, re, sys, csv, glob, json, hashlib, collections
from config import DATA_DIR, OUT_DIR
PK = os.path.join(DATA_DIR, "ParkD_mirror", "Parkinsons_image_classification-master", "data")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def clean(fs): return sorted(f for f in fs if "__MACOSX" not in f and not os.path.basename(f).startswith("._"))
files = []
for sub, lab, pre in (("SpiralControl", 0, "C"), ("SpiralPatients", 1, "P")):
    for f in clean(glob.glob(os.path.join(DATA_DIR, "HandPD", sub, "*.jpg"))):
        files.append(dict(dataset="HandPD", path=f, label=lab, sid=pre + re.match(r"(\d+)-", os.path.basename(f)).group(1)))
for d, sub, lab in (("NH_healthy", "HealthySpiral", 0), ("NH_patient", "PatientSpiral", 1)):
    for f in clean(glob.glob(os.path.join(DATA_DIR, d, sub, "*.jpg"))):
        files.append(dict(dataset="NewHandPD", path=f, label=lab, sid=re.search(r"([HP]\d+)", os.path.basename(f)).group(1)))
for sub in ("spiral", os.path.join("drawings", "spiral")):
    for cls, lab in (("healthy", 0), ("parkinson", 1)):
        for f in clean(glob.glob(os.path.join(PK, sub, "*", cls, "*.png"))):
            files.append(dict(dataset="ParkD", path=f, label=lab, sid=re.search(r"V\d+[A-Z]{2}", os.path.basename(f)).group(0), copy="drawings" if "drawings" in sub else "spiral"))
for r in files: r["sha256"] = sha(r["path"]); r["rel"] = os.path.relpath(r["path"], DATA_DIR).replace("\\", "/")
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
byhash = collections.defaultdict(list)
for r in files: n = f"{r['dataset']}:{r['sid']}"; find(n); byhash[r["sha256"]].append(n)
for ns in byhash.values():
    for n in ns[1:]:
        a, b = find(ns[0]), find(n)
        if a != b: par[b] = a
comp = collections.defaultdict(list)
for n in list(par): comp[find(n)].append(n)
cid = {}
for k, ns in enumerate(sorted(comp.values(), key=lambda v: sorted(v)[0])):
    for n in ns: cid[n] = f"K{k:04d}"
for r in files: r["cluster"] = cid[f"{r['dataset']}:{r['sid']}"]
H = {ds: {r["sha256"] for r in files if r["dataset"] == ds} for ds in ("HandPD", "NewHandPD", "ParkD")}
nh = [r for r in files if r["dataset"] == "NewHandPD"]; sp = [r for r in files if r["dataset"] in ("HandPD", "NewHandPD")]; pk = [r for r in files if r["dataset"] == "ParkD"]
checks = {"HandPD_files": (len([r for r in files if r["dataset"] == "HandPD"]), 368), "NewHandPD_files": (len(nh), 264),
          "NH_images_identical_to_HandPD": (sum(r["sha256"] in H["HandPD"] for r in nh), 144),
          "SP_clean_unique_images": (len({r["sha256"] for r in sp}), 488), "SP_clean_clusters": (len({r["cluster"] for r in sp}), 122),
          "ParkD_files": (len(pk), 204), "ParkD_unique_images": (len(H["ParkD"]), 102), "ParkD_codes": (len({r["sid"] for r in pk}), 28),
          "labels_consistent_within_clusters": (all(len({x["label"] for x in files if x["cluster"] == c}) == 1 for c in set(cid.values())), True),
          "no_hash_shared_SP_ParkD": (len((H["HandPD"] | H["NewHandPD"]) & H["ParkD"]), 0)}
ok = all(a == b for a, b in checks.values())
with open(os.path.join(OUT_DIR, "clusters.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["file", "sha256", "cluster_id", "dataset", "parsed_id", "label", "parkd_copy"])
    for r in files: w.writerow([r["rel"], r["sha256"], r["cluster"], r["dataset"], r["sid"], r["label"], r.get("copy", "")])
json.dump({"checks": {k: {"observed": a, "expected": b, "pass": a == b} for k, (a, b) in checks.items()}, "passed": ok}, open(os.path.join(OUT_DIR, "gate.json"), "w"), indent=1)
for k, (a, b) in checks.items(): print("PASS" if a == b else "FAIL", k, a, b)
print("GATE PASSED" if ok else "GATE FAILED"); sys.exit(0 if ok else 1)
