"""Step E0: pairing audit of NewHandPD image <-> spiral-signal pairs (rule in the restore pre-registration Step E0). Output: results/step_E0.json"""
import sys, os, re, io, zipfile, hashlib, collections, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as rc
IC = os.path.join(rc.DATA_DIR, "identity_checks")
sig = {}   # ID -> {k: (sha, header dict, path)}
for z in ("HealthySignal.zip", "PatientSignal.zip"):
    zz = zipfile.ZipFile(os.path.join(IC, z))
    for n in zz.namelist():
        m = re.search(r"Signal/sigSp(\d)-([HP]\d+)\.txt$", n)
        if not m or "__MACOSX" in n: continue
        b = zz.read(n); hdr = dict(re.findall(r"#<(\w+)>([^<]*)</\1>", b.decode("latin-1")))
        sig.setdefault(m.group(2), {})[int(m.group(1))] = {"sha": hashlib.sha256(b).hexdigest(), "hdr": hdr, "zip": z, "member": n}
nh = [r for r in rc.ROWS if r["dataset"] == "NewHandPD"]
ids = sorted({r["parsed_id"] for r in nh}, key=lambda s: (s[0], int(s[1:])))
img = {i: tuple(sorted(r["sha256"] for r in nh if r["parsed_id"] == i)) for i in ids}
lab = {i: [r["label"] for r in nh if r["parsed_id"] == i][0] for i in ids}
sg = {i: tuple(sorted(v["sha"] for v in sig.get(i, {}).values())) for i in ids}
by_img = collections.defaultdict(list); by_sig = collections.defaultdict(list)
for i in ids:
    by_img[img[i]].append(i)
    if sg[i]: by_sig[sg[i]].append(i)
# image sharing at the level of any single file too
def shares(i, j, d): return bool(set(d[i]) & set(d[j]))
table, keep, drop = [], [], {}
for i in ids:
    img_mates = [j for j in ids if j != i and shares(i, j, img)]
    sig_mates = [j for j in ids if j != i and sg[i] and shares(i, j, sg)]
    if not img_mates and not sig_mates: dec = "keep"
    elif img_mates and set(img_mates) == set(sig_mates) and all(img[j] == img[i] and sg[j] == sg[i] for j in img_mates):
        grp = sorted([i] + img_mates, key=lambda s: int(s[1:])); dec = "keep (representative)" if i == grp[0] else f"drop (duplicate of {grp[0]})"
    elif img_mates and sig_mates and set(img_mates) != set(sig_mates): dec = "drop (images match one ID, signals match another)"
    elif img_mates and not sig_mates: dec = "drop (identical images, different signals)"
    elif sig_mates and not img_mates: dec = "drop (signals shared with another ID, images not)"
    else: dec = "drop (mixed)"
    hp = sorted({x["parsed_id"] for x in rc.ROWS if x["dataset"] == "HandPD" and x["sha256"] in set(img[i])})
    pids = sorted({v["hdr"].get("Person_ID_Number", "") for v in sig.get(i, {}).values()})
    ages = sorted({v["hdr"].get("Age", "") for v in sig.get(i, {}).values()}); gend = sorted({v["hdr"].get("Gender", "") for v in sig.get(i, {}).values()})
    table.append({"id": i, "label": lab[i], "n_images": len(img[i]), "n_spiral_signals": len(sg[i]), "image_mates": img_mates, "signal_mates": sig_mates,
                  "images_identical_to_HandPD": hp, "signal_person_ids": pids, "signal_ages": ages, "signal_genders": gend, "decision": dec,
                  "cluster_id": [r["cluster_id"] for r in nh if r["parsed_id"] == i][0]})
    (keep if dec.startswith("keep") else []).append(i)
kept = [t for t in table if t["decision"].startswith("keep")]
# person-ID collisions among kept IDs (descriptive)
pid_map = collections.defaultdict(list)
for t in kept:
    for p in t["signal_person_ids"]: pid_map[p].append(t["id"])
OUT = {"rule": "the restore pre-registration Step E0", "table": table, "kept_ids": [t["id"] for t in kept],
       "counts": {"all": len(ids), "kept": len(kept), "kept_PD": sum(t["label"] for t in kept), "kept_HC": sum(1 - t["label"] for t in kept),
                  "kept_with_images_identical_to_HandPD": sum(1 for t in kept if t["images_identical_to_HandPD"]),
                  "kept_PD_with_images_identical_to_HandPD": sum(1 for t in kept if t["images_identical_to_HandPD"] and t["label"] == 1)},
       "dropped": {t["id"]: t["decision"] for t in table if not t["decision"].startswith("keep")},
       "kept_ids_with_multiple_person_ids_in_headers": [t["id"] for t in kept if len(t["signal_person_ids"]) > 1],
       "person_ids_shared_by_several_kept_ids": {p: v for p, v in pid_map.items() if len(v) > 1},
       "signal_members": {i: {k: v["member"] for k, v in sig.get(i, {}).items()} for i in ids}}
rc.save_json("step_E0.json", OUT)
print(json.dumps({k: OUT[k] for k in ("counts", "dropped", "kept_ids_with_multiple_person_ids_in_headers", "person_ids_shared_by_several_kept_ids")}, indent=1))
