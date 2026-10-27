"""P7a frozen ViT-B/16 (IMAGENET1K_V1, CLS token 768-d after final LayerNorm; heads -> Identity), same 224x224 PIL resize + ImageNet norm
as the ResNet-18 pipeline. Locked LR. Spec: PREREG.md P7(a). Output: results/P7a_vit.json"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torchvision
import common as pc, pp, util
T = util.Timer("P7a"); T.__enter__()
def register_vit():
    if "vitb16" not in pc._NETS:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = torchvision.models.vit_b_16(weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1); m.heads = torch.nn.Identity()
        pc._NETS["vitb16"] = (m.eval().to(dev), dev)
register_vit()
MK = {"rgb": pc.load, "bin": lambda r: pp.binr(pc.load(r)), "draw": lambda r: pc.render(pc.load(r), "draw"), "templ": lambda r: pc.render(pc.load(r), "templ")}
def F(rr, k): return pc.feats(rr, k, MK[k], backbone="vitb16")
SP, P, NHd = pc.S("SP_clean"), pc.S("ParkD"), pc.S("NH_ddp")
OUT = {"spec": "PREREG.md P7(a)", "label": "descriptive", "backbone": "torchvision vit_b_16 IMAGENET1K_V1, CLS token (768-d)", "dim": int(F(P[:2], "rgb").shape[1])}
W, O = {}, {}
for nm, rr, k in [("SP_clean_rgb", SP, "rgb"), ("ParkD_rgb", P, "rgb"), ("SP_clean_draw", SP, "draw"), ("SP_clean_templ", SP, "templ")]:
    W[nm], O[nm] = pp.within_full(F(rr, k), rr); print("within", nm, round(W[nm]["mean_bacc"], 3), np.round(W[nm]["seed_pooled_CI"]["bacc"], 3), flush=True)
OUT["within"] = W; y, c = pc.y_of(SP), pc.c_of(SP)
OUT["decomposition_paired"] = {f"{a}-{b}": pp.seedpooled_paired(y, c, O[f"SP_clean_{a}"], O[f"SP_clean_{b}"]) for a, b in [("rgb", "templ"), ("rgb", "draw"), ("templ", "draw")]}
pc.save_json("P7a_vit.json", OUT)
OUT["transfer"] = {}; S = {}
for nm, a, ka, b, kb in [("SP_clean->ParkD (A0)", SP, "rgb", P, "rgb"), ("ParkD->SP_clean", P, "rgb", SP, "rgb"), ("NH_ddp->ParkD", NHd, "rgb", P, "rgb"),
                         ("SP_clean draw->ParkD bin (A3)", SP, "draw", P, "bin")]:
    d, S[nm] = pp.cell(F(a, ka), a, F(b, kb), b, "ViT-B/16 frozen"); OUT["transfer"][nm] = d
    print(nm, round(d["point"]["bacc"], 3), np.round(d["CI"]["bacc"], 3), "auc", round(d["point"]["auc"], 3), np.round(d["CI"]["auc"], 3), d["reading"], flush=True)
yP, cP = pc.y_of(P), pc.c_of(P)
OUT["A3-A0_paired"] = {"bacc": pc.paired(yP, cP, S["SP_clean draw->ParkD bin (A3)"], S["SP_clean->ParkD (A0)"], "bacc"),
                       "auc": pc.paired(yP, cP, S["SP_clean draw->ParkD bin (A3)"], S["SP_clean->ParkD (A0)"], "auc")}
s = pp.sep_full(F(pc.S("SP_clean", True), "rgb"), pc.S("SP_clean", True), F(pc.S("ParkD", True), "rgb"), pc.S("ParkD", True))
OUT["separability_SP_clean_HC_vs_ParkD_HC"] = s; print("sep", round(s["mean"], 3), np.round(s["seed_pooled_CI"], 3))
np.save(os.path.join(pc.CACHE, "vit_scores_A0.npy"), S["SP_clean->ParkD (A0)"])
cw = pc.save_json("P7a_vit.json", OUT); print("CW", cw); T.__exit__(None, None, None)
