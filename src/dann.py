"""P7c DANN on frozen ResNet-18 rgb features vs source-only MLP (10 seeds each). TRANSDUCTIVE: target images are seen without labels.
Spec: PREREG.md P7(c). Output: results/P7c_dann.json"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
import common as pc, pp, util
T = util.Timer("P7c"); T.__enter__()
TRANS = "TRANSDUCTIVE: target images are seen during training without labels"
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.f = nn.Sequential(nn.Linear(512, 256), nn.ReLU()); s.c = nn.Linear(256, 2); s.d = nn.Linear(256, 1)
def run(Xs, ys, Xt, seed, dann, epochs=200, bs=64, dev="cpu"):
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    sc = StandardScaler().fit(Xs); xs = torch.tensor(sc.transform(Xs), dtype=torch.float32); xt = torch.tensor(sc.transform(Xt), dtype=torch.float32)
    y = torch.tensor(ys); w = torch.tensor([len(ys) / (2 * (ys == k).sum()) for k in (0, 1)], dtype=torch.float32)
    m = Net(); opt = torch.optim.Adam(m.parameters(), lr=1e-3); ce = nn.CrossEntropyLoss(weight=w); bce = nn.BCEWithLogitsLoss()
    spe = math.ceil(len(ys) / bs); tot = epochs * spe; step = 0; tq = rng.permutation(len(xt)); tp = 0
    for ep in range(epochs):
        order = rng.permutation(len(ys))
        for i in range(spe):
            b = order[i * bs:(i + 1) * bs]; h = m.f(xs[b]); loss = ce(m.c(h), y[b])
            if dann:
                p = step / tot; lam = 2 / (1 + math.exp(-10 * p)) - 1
                if tp + bs > len(tq): tq = rng.permutation(len(xt)); tp = 0
                tb = tq[tp:tp + bs] if len(xt) >= bs else rng.choice(len(xt), bs); tp += bs
                ht = m.f(xt[tb]); dl = torch.cat([m.d(GRL.apply(h, lam)), m.d(GRL.apply(ht, lam))]).squeeze(1)
                dy = torch.cat([torch.zeros(len(b)), torch.ones(len(tb))]); loss = loss + bce(dl, dy)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
    with torch.no_grad(): return torch.softmax(m.c(m.f(xt)), 1)[:, 1].numpy()
SP, P = pc.S("SP_clean"), pc.S("ParkD"); F = lambda rr: pc.feats(rr, "rgb", pc.load)
OUT = {"spec": "PREREG.md P7(c)", "label": "descriptive; " + TRANS, "directions": {}}
for nm, a, b in [("SP_clean->ParkD", SP, P), ("ParkD->SP_clean", P, SP)]:
    Xa, Xb, ya = F(a), F(b), pc.y_of(a); yb, cb = pc.y_of(b), pc.c_of(b); D = {"note": TRANS}
    _, frozen = pc.transfer(Xa, a, Xb, b); S = {}
    for arm, dann in (("source_only_MLP", False), ("DANN", True)):
        sc = [run(Xa, ya, Xb, s, dann) for s in range(10)]; S[arm] = np.mean(sc, 0)
        per = [pc.met(yb, s_) for s_ in sc]; ba = [q["bacc"] for q in per]
        D[arm] = {"per_seed": per, "mean_bacc": float(np.mean(ba)), "seed_SD_bacc": float(np.std(ba, ddof=1)),
                  "mean_auc": float(np.mean([q["auc"] for q in per])), "seed_averaged_scores": {"point": pc.met(yb, S[arm]), "CI": pc.boot(yb, cb, lambda i: pc.met(yb[i], S[arm][i]))}}
        print(nm, arm, round(D[arm]["mean_bacc"], 3), "SD", round(D[arm]["seed_SD_bacc"], 3), "avg", round(D[arm]["seed_averaged_scores"]["point"]["bacc"], 3), np.round(D[arm]["seed_averaged_scores"]["CI"]["bacc"], 3), flush=True)
    D["DANN_minus_source_only (primary reading)"] = {"bacc": pc.paired(yb, cb, S["DANN"], S["source_only_MLP"], "bacc"), "auc": pc.paired(yb, cb, S["DANN"], S["source_only_MLP"], "auc")}
    D["DANN_minus_frozen_LR"] = {"bacc": pc.paired(yb, cb, S["DANN"], frozen, "bacc"), "auc": pc.paired(yb, cb, S["DANN"], frozen, "auc")}
    print(nm, "DANN-src", D["DANN_minus_source_only (primary reading)"]["bacc"], flush=True)
    OUT["directions"][nm] = D; pc.save_json("P7c_dann.json", OUT)
cw = pc.save_json("P7c_dann.json", OUT); print("CW", cw); T.__exit__(None, None, None)
