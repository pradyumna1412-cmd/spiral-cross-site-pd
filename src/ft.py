"""Fine-tuning recipe (fixed in the restore pre-registration, Step E3).
ResNet-18 ImageNet init, fc=Linear(512,2); Adam lr 1e-4 all params, no weight decay; 15 epochs; batch 32; last epoch.
Train aug: resize 240x240 -> RandomResizedCrop(224, scale (0.85,1), ratio (0.95,1.05)) -> RandomRotation(10, white fill); no flips.
Eval: resize 224x224. ImageNet normalisation. Loss: class-weighted (n/(2 n_c)) soft-target cross-entropy (hard labels = targets in {0,1}).
cudnn deterministic, benchmark off; torch/numpy/random seeded with s.
"""
import random
import numpy as np, torch, torch.nn as nn, torchvision
from torchvision import transforms
EPOCHS, BATCH, LR = 15, 32, 1e-4
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TR = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05)), transforms.RandomRotation(10, fill=255), transforms.ToTensor(), NORM])
def prep_train(im): return im.convert("RGB").resize((240, 240))
def ev_tensor(im): return NORM(transforms.functional.to_tensor(im.convert("RGB").resize((224, 224))))
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
def make_model():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Linear(512, 2); return m
def train(ims240, y, target, seed, dev="cuda"):
    """ims240: list of PIL 240x240; y: hard labels (for class weights); target: soft PD targets in [0,1]."""
    seed_all(seed); m = make_model().to(dev); opt = torch.optim.Adam(m.parameters(), lr=LR)
    y = np.asarray(y); w = {c: len(y) / (2 * (y == c).sum()) for c in (0, 1)}; wv = torch.tensor([w[v] for v in y], dtype=torch.float32)
    tt = torch.tensor(target, dtype=torch.float32); rng = np.random.default_rng(seed)
    for ep in range(EPOCHS):
        m.train(); order = rng.permutation(len(y))
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]; x = torch.stack([TR(ims240[j]) for j in b]).to(dev)
            logp = torch.log_softmax(m(x), 1); t = tt[b].to(dev)
            loss = (wv[b].to(dev) * -(t * logp[:, 1] + (1 - t) * logp[:, 0])).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()
@torch.no_grad()
def predict(m, ims, dev="cuda", bs=64):
    out = []
    for i in range(0, len(ims), bs):
        out.append(torch.softmax(m(torch.stack([ev_tensor(im) for im in ims[i:i + bs]]).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)
def gradcam(m, ims, dev="cuda"):
    """Grad-CAM for class 1 at layer4[-1]; ReLU, bilinear upsample to 224, divide by per-image max."""
    acts, grads = {}, {}
    def fh(mod, i, o):
        acts["a"] = o; o.register_hook(lambda g: grads.__setitem__("g", g))
    h1 = m.layer4[-1].register_forward_hook(fh)
    class _N:
        def remove(self): pass
    h2 = _N()
    maps = []
    for im in ims:
        x = ev_tensor(im)[None].to(dev).requires_grad_(True); m.zero_grad(); out = m(x); out[0, 1].backward()
        a, g = acts["a"][0], grads["g"][0]; cam = torch.relu((g.mean((1, 2))[:, None, None] * a).sum(0))
        cam = torch.nn.functional.interpolate(cam[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        mx = cam.max(); cam = cam / mx if mx > 0 else cam; maps.append(cam.detach().cpu().numpy())
    h1.remove(); h2.remove(); return np.array(maps)
