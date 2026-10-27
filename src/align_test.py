"""Intensity / resolution alignment arms. Output: results/align.json (+ results/align_probs.npz)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import common as ac

SP, PK = ac.S("SP_clean"), ac.S("ParkD")
def lum_stats(im):
    a = np.asarray(im.convert("RGB"), np.float32); l = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return float(l.mean()), float(max(l.std(), 1e-3))
def op_int(im, tgt):
    mu, sd = lum_stats(im); a = np.asarray(im.convert("RGB"), np.float32)
    return Image.fromarray(np.clip((a - mu) * (tgt[1] / sd) + tgt[0], 0, 255).astype(np.uint8))
def op_res(im):
    W, H = im.size; k = 256 / max(W, H)
    return im.resize((max(1, round(W * k)), max(1, round(H * k))), Image.BICUBIC).resize((W, H), Image.BICUBIC)
def stats(rr): s = np.array([lum_stats(ac.load(r)) for r in ac._uniq(rr)]); return (float(s[:, 0].mean()), float(s[:, 1].mean()))
if __name__ == "__main__":
    TG = {"toParkD": stats(PK), "toSP": stats(SP), "pooled": stats(SP + PK)}
    OPS = {"raw": lambda r: ac.load(r)}
    for t in TG:
        OPS[f"int_{t}"] = (lambda r, t=t: op_int(ac.load(r), TG[t]))
        OPS[f"int_{t}_res"] = (lambda r, t=t: op_res(op_int(ac.load(r), TG[t])))
    OPS["res"] = lambda r: op_res(ac.load(r))
    def X(rr, key): return ac.feats(rr, "rgb" if key == "raw" else f"al_{key}", OPS[key])
    ARMS = {"SP->ParkD": {"train": SP, "test": PK, "arms": {
                "baseline": ("raw", "raw"), "A_intensity": ("int_pooled", "int_pooled"), "A_resolution": ("res", "res"), "A_both": ("int_pooled_res", "int_pooled_res"),
                "B_intensity": ("int_toParkD", "raw"), "B_resolution": ("res", "raw"), "B_both": ("int_toParkD_res", "raw"),
                "C_intensity": ("raw", "int_toSP"), "C_resolution": None, "C_both": None}},
            "ParkD->SP": {"train": PK, "test": SP, "arms": {
                "baseline": ("raw", "raw"), "A_intensity": ("int_pooled", "int_pooled"), "A_resolution": ("res", "res"), "A_both": ("int_pooled_res", "int_pooled_res"),
                "B_intensity": ("int_toSP", "raw"), "B_resolution": None, "B_both": None,
                "C_intensity": ("raw", "int_toParkD"), "C_resolution": ("raw", "res"), "C_both": ("raw", "int_toParkD_res")}}}
    NA = {("SP->ParkD", "C_resolution"): "not applicable: ParkD images (256 px) cannot be raised to São Paulo resolution",
          ("SP->ParkD", "C_both"): "not applicable: its resolution part would need upsampling ParkD; C is run with intensity only",
          ("ParkD->SP", "B_resolution"): "not applicable: ParkD training images cannot be raised to São Paulo resolution",
          ("ParkD->SP", "B_both"): "not applicable: its resolution part would need upsampling ParkD"}
    M = ("bacc", "sens", "spec", "auc", "ece")
    def pdiff(y, c, pa, pb):
        pt = {m: ac.met(y, pa)[m] - ac.met(y, pb)[m] for m in M}
        cis = ac.boot(y, c, lambda i: {m: ac.met(y[i], pa[i])[m] - ac.met(y[i], pb[i])[m] for m in M})
        return {m: {"point": float(pt[m]), "CI": cis[m]} for m in M}
    OUT = {"spec": "align pre-registration (intensity / resolution alignment arms)", "targets": TG, "directions": {}}; PR = {}
    for d, cfg in ARMS.items():
        y, c = ac.y_of(cfg["test"]), ac.c_of(cfg["test"]); D = {}; P = {}
        for arm, ops in cfg["arms"].items():
            if ops is None: D[arm] = {"status": NA[(d, arm)]}; continue
            res, p = ac.transfer(X(cfg["train"], ops[0]), cfg["train"], X(cfg["test"], ops[1]), cfg["test"])
            D[arm] = {"train_op": ops[0], "test_op": ops[1], "metrics": res["point"], "CI": res["CI"]}; P[arm] = p
            print(d, arm, {m: round(res["point"][m], 3) for m in M}, flush=True)
        for arm in P:
            if arm == "baseline": continue
            D[arm]["vs_baseline"] = pdiff(y, c, P[arm], P["baseline"])
            op = arm.split("_", 1)[1]
            if arm[0] in "BC" and f"A_{op}" in P: D[arm]["vs_A"] = pdiff(y, c, P[arm], P[f"A_{op}"])
        OUT["directions"][d] = D; PR.update({f"{d}|{k}": v for k, v in P.items()})
    # primary test
    pc = OUT["directions"]["SP->ParkD"]["C_intensity"]["vs_baseline"]
    OUT["primary"] = {"test": "C_intensity vs baseline, SP->ParkD", "delta_bacc": pc["bacc"], "delta_sens": pc["sens"],
                      "verdict": "success" if pc["bacc"]["CI"][0] > 0 else ("harm (CI entirely below 0)" if pc["bacc"]["CI"][1] < 0 else "failure (CI includes 0)")}
    np.savez(os.path.join(ac.RES, "align_probs.npz"), **{k.replace(">", "").replace("|", "__"): v for k, v in PR.items()})
    cw = ac.save_json("align.json", OUT); print("PRIMARY", OUT["primary"]); print("DONE convergence_warnings", cw)
