"""P6 site-agnostic hand-crafted features, frozen in PREREG.md P6. Input: a binarised drawing image (black ink on white)."""
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize
import common as pc
NAMES = ["ink_frac_in_bbox", "stroke_width_2xmedianEDT", "n_components_ge5px", "skeleton_len_over_bbox_diag", "radial_irregularity", "hf_energy_frac"]
def crossings(rr, tol=2.0):
    """Merge sorted radii within tol px of each other into one crossing (mean)."""
    out, grp = [], [rr[0]]
    for v in rr[1:]:
        if v - grp[-1] <= tol: grp.append(v)
        else: out.append(float(np.mean(grp))); grp = [v]
    out.append(float(np.mean(grp))); return out
def features(im_bin):
    fit = pc.bbox_fit(im_bin, 512); ink = np.asarray(fit.convert("L")) < 128
    f = [np.nan] * 6
    if not ink.any(): return f
    ys, xs = np.where(ink); bb_area = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1); diag = np.hypot(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
    f[0] = ink.sum() / bb_area
    f[1] = 2 * float(np.median(ndimage.distance_transform_edt(ink)[ink]))
    lab, n = ndimage.label(ink, structure=np.ones((3, 3), int)); sizes = np.bincount(lab.ravel())[1:]; f[2] = int((sizes >= 5).sum())
    sk = skeletonize(ink); f[3] = sk.sum() / diag
    cy, cx = ys.mean(), xs.mean(); sy, sx = np.where(sk)
    th = (np.degrees(np.arctan2(sy - cy, sx - cx)) + 360) % 360; r = np.hypot(sy - cy, sx - cx); b = np.minimum(th.astype(int), 359)
    cross = {}
    for k in range(360):
        rr = np.sort(r[b == k])
        if len(rr): cross[k] = crossings(rr)
    sds = [np.std(np.diff(v)) for v in cross.values() if len(v) >= 3]
    if sds: f[4] = float(np.mean(sds))
    res = []
    for t in range(max((len(v) for v in cross.values()), default=0)):
        ang = np.array([k for k, v in cross.items() if len(v) > t]);
        if len(ang) < 90: continue
        rad = np.array([cross[k][t] for k in ang]); full = np.arange(ang.min(), ang.max() + 1)
        prof = np.interp(full, ang, rad); res.append(prof - np.polyval(np.polyfit(full, prof, 1), full))
    if res:
        s = np.concatenate(res); s = s - s.mean(); pw = np.abs(np.fft.rfft(s)) ** 2; fr = np.fft.rfftfreq(len(s), 1.0)
        tot = pw[1:].sum(); f[5] = float(pw[1:][fr[1:] > 1 / 16].sum() / tot) if tot > 0 else np.nan
    return [float(x) for x in f]
