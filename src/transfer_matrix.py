"""P2 complete transfer matrix. Spec: PREREG.md P2. Output: results/P2_transfer.json"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as pc, pp, util
T = util.Timer("P2"); T.__enter__()
def F(rr): return pc.feats(rr, "rgb", pc.load)
def sub(a, b):
    cb = set(pc.c_of(b)); return [r for r in a if r["cluster_id"] not in cb]
H, NHd, P, SP, HU, NN = (pc.S(k) for k in ("HandPD", "NH_ddp", "ParkD", "SP_clean", "HandPD_unseen", "NH_new"))
CELLS = [("HandPD->NH_ddp", sub(H, NHd), NHd, "train = HandPD minus clusters in NH_ddp (= HandPD_unseen)"),
         ("NH_ddp->HandPD", sub(NHd, H), H, "train = NH_ddp minus clusters in HandPD (= NH_new); training set has 2 PD clusters"),
         ("HandPD->ParkD", H, P, ""), ("ParkD->HandPD", P, H, ""), ("NH_ddp->ParkD", NHd, P, ""), ("ParkD->NH_ddp", P, NHd, ""),
         ("SP_clean->ParkD", SP, P, ""), ("ParkD->SP_clean", P, SP, ""), ("NH_ddp->HandPD_unseen", NHd, HU, ""),
         ("HandPD->NH_new", H, NN, ""), ("ParkD->NH_new", P, NN, "")]
OUT = {"spec": "PREREG.md P2", "label": "descriptive (T1 and T6 are confirmatory; see P9)", "cells": {}, "as_is_reference": {}}
for nm, a, b, note in CELLS:
    d, _ = pp.cell(F(a), a, F(b), b, note); OUT["cells"][nm] = d
    print(f"{nm:24s} bacc {d['point']['bacc']:.3f} {np.round(d['CI']['bacc'], 3)} auc {d['point']['auc']:.3f} {np.round(d['CI']['auc'], 3)} "
          f"p_b {d['permutation']['p_bacc']:.4f} p_a {d['permutation']['p_auc']:.4f} {'UNDERPOWERED' if d['underpowered'] else ''} | {d['reading']}", flush=True)
    pc.save_json("P2_transfer.json", OUT)
for nm, a, b in [("HandPD->NH_ddp(as-is)", H, NHd), ("NH_ddp->HandPD(as-is)", NHd, H)]:
    d, _ = pp.cell(F(a), a, F(b), b, "contains identical images in training and test; not a valid transfer estimate", perm=False)
    OUT["as_is_reference"][nm] = d; print(nm, round(d["point"]["bacc"], 3), round(d["point"]["auc"], 3))
# ParkD -> NewHandPD, old ID-grouped definition: all 264 files, bootstrap by NewHandPD parsed ID
NHall = [dict(r, cluster_id="NHID:" + r["parsed_id"]) for r in pc.ROWS if r["dataset"] == "NewHandPD"]
d_old, _ = pc.transfer(F(P), P, pc.feats(NHall, "rgb", pc.load), NHall)
c6 = OUT["cells"]["ParkD->NH_ddp"]
OUT["ParkD_NH_recheck"] = {
    "ParkD->NH_ddp_cluster": {"bacc": c6["point"]["bacc"], "CI": c6["CI"]["bacc"], "auc": c6["point"]["auc"], "n_test": c6["n_test"]},
    "ParkD->NewHandPD_ID_grouped": {"bacc": d_old["point"]["bacc"], "CI": d_old["CI"]["bacc"], "auc": d_old["point"]["auc"], "n_test": d_old["n_test"], "locked": 0.313},
    "differences": ["ParkD->NH_ddp: 244 unique NewHandPD images; bootstrap over identity clusters (internal duplicate IDs merged into one cluster).",
                    "ParkD->NewHandPD (old): all 264 files including the 20 internal duplicate files; bootstrap over the 66 parsed NewHandPD IDs (duplicates under different IDs count as different subjects)."],
    "draft_0.320_check": "confirmed (rounds to 0.320)" if round(c6["point"]["bacc"], 3) == 0.320 else f"corrected: cluster-grouped ParkD->NH_ddp bacc = {c6['point']['bacc']:.3f}"}
print(OUT["ParkD_NH_recheck"])
cw = pc.save_json("P2_transfer.json", OUT); print("CW", cw); T.__exit__(None, None, None)
