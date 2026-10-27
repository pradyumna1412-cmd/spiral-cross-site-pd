"""Q5 PLOS figures (matplotlib only; Okabe-Ito colour-blind-safe palette; no titles inside images). Output: figures/paper/*.tif (LZW, 400 ppi) + *.png previews,
FIGURE_SOURCES.md. Values come from OUT_DIR JSONs; Fig2 images from the raw files; Fig5 scores are the deterministic SP_clean->ParkD scores recomputed
with pc.transfer and checked against P2 (results/Q5_figure_checks.json)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import common as pc, pp
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = pc.RES; OUTD = os.path.join(pc.FIG, "paper"); os.makedirs(OUTD, exist_ok=True)
DOC = pc.RES  # where FIGURE_SOURCES.md is written
J = lambda n: json.load(open(os.path.join(R, n)))
OK = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400})
DPI = 400; SRC = {}; CHECK = {}
def save(fig, name, sources):
    t = os.path.join(OUTD, name + ".tif"); fig.savefig(t, dpi=DPI, format="tiff", pil_kwargs={"compression": "tiff_lzw"}, bbox_inches="tight")
    fig.savefig(os.path.join(OUTD, name + ".png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    im = Image.open(t); SRC[name] = {"sources": sources, "size_MB": round(os.path.getsize(t) / 1e6, 2), "pixels": im.size, "dpi": [round(float(x)) for x in im.info.get("dpi", (DPI, DPI))]}
    print(name, SRC[name]["size_MB"], "MB", im.size, flush=True)
def errbar(ax, y, pt, ci, color, marker="o", label=None, mfc=None, ls="-"):
    ax.plot([ci[0], ci[1]], [y, y], color=color, lw=1.4, ls=ls); ax.plot(pt, y, marker, color=color, mfc=mfc or color, ms=5, label=label)

# ---------------------------------------------------------------- Fig2 example images (licence-gated name)
fig2_ok = False  # Q4: no dataset licence found that allows CC BY republication (LICENSES_FOUND.md)
name2 = "Fig2" if fig2_ok else "Fig2_DO_NOT_SUBMIT_licence_unclear"
sets = [("HandPD", pc.S("HandPD")), ("NewHandPD (NH_new)", pc.S("NH_new")), ("ParkD", pc.S("ParkD"))]
fig, axs = plt.subplots(6, 4, figsize=(7.5, 11.2)); picks = {}
for si, (nm, rr) in enumerate(sets):
    for li, lab in enumerate((0, 1)):
        r = sorted([x for x in rr if x["label"] == lab], key=lambda x: os.path.basename(x["file"]))[0]; picks[f"{nm} {'HC' if lab == 0 else 'PD'}"] = r["file"]
        im = pc.load(r); row = si * 2 + li
        for ci_, (vn, img) in enumerate([("raw", im), ("drawing-only", pc.render(im, "draw")), ("template-only", pc.render(im, "templ")), ("bin", pp.binr(im))]):
            a = axs[row, ci_]; a.imshow(np.asarray(img)); a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_visible(False)
            if row == 0: a.set_xlabel(vn, fontsize=8); a.xaxis.set_label_position("top")
            if ci_ == 0: a.set_ylabel(f"{nm}\n{'HC' if lab == 0 else 'PD'}", fontsize=7)
fig.tight_layout(); save(fig, name2, {"images": picks, "rule": "first HC and first PD image by sorted file name in each set; masks are the locked masks (pc.render, pp.binr)",
                                      "licence": "LICENSES_FOUND.md / results/Q4_licences.json: no licence allowing CC BY republication was found"})

# ---------------------------------------------------------------- Fig3 transfer matrix heatmap
p2 = J("P2_transfer.json")["cells"]; srcs = ["HandPD", "NH_ddp", "ParkD", "SP_clean"]; tgts = ["HandPD", "HandPD_unseen", "NH_ddp", "NH_new", "ParkD", "SP_clean"]
M = np.full((len(srcs), len(tgts)), np.nan)
for k, v in p2.items():
    a, b = k.split("->"); M[srcs.index(a), tgts.index(b)] = v["point"]["bacc"]
fig, ax = plt.subplots(figsize=(7.5, 4.0)); cm = plt.get_cmap("cividis").copy(); cm.set_bad("#f2f2f2")
h = ax.imshow(np.ma.masked_invalid(M), cmap=cm, vmin=0.3, vmax=0.9, aspect="auto")
for k, v in p2.items():
    a, b = k.split("->"); i, j = srcs.index(a), tgts.index(b); val = v["point"]["bacc"]; col = "white" if val < 0.6 else "black"
    ax.text(j, i - 0.18, f"{val:.3f}", ha="center", va="center", fontsize=8, fontweight="bold", color=col)
    ax.text(j, i + 0.08, f"AUROC {v['point']['auc']:.3f}", ha="center", va="center", fontsize=6.5, color=col)
    ax.text(j, i + 0.30, f"PD/HC {v['n_test']['PD_clusters']}/{v['n_test']['HC_clusters']}", ha="center", va="center", fontsize=6, color=col)
    if v["underpowered"]: ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", edgecolor="#ffffff" if val < 0.6 else "#444444", lw=0))
ax.set_xticks(range(len(tgts))); ax.set_xticklabels(tgts, rotation=20); ax.set_yticks(range(len(srcs))); ax.set_yticklabels(srcs)
ax.set_xlabel("Target (test) set; cell text: balanced accuracy, AUROC, test PD/HC clusters; hatched = underpowered (< 5 PD clusters)"); ax.set_ylabel("Source (training) set")
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(h, ax=ax, fraction=0.03); cb.set_label("Balanced accuracy at threshold 0.5 (fraction)")
save(fig, "Fig3", {"file": "results/P2_transfer.json", "keys": "cells/<cell>/point/bacc, point/auc, n_test/PD_clusters, n_test/HC_clusters, underpowered (hatched)"})

# ---------------------------------------------------------------- Fig4 forest plot (Table 4 models, both directions)
p7a, p7b, p7c, p6 = J("P7a_vit.json"), J("P7b_finetune.json"), J("P7c_dann.json"), J("P6_handcrafted.json")
dirs = ["SP_clean->ParkD", "ParkD->SP_clean"]
def rows(d):
    out = [("Frozen ResNet-18 + LR", "det", p2[d]["point"], p2[d]["CI"]),
           ("Frozen ViT-B/16 + LR", "det", p7a["transfer"]["SP_clean->ParkD (A0)" if d == dirs[0] else "ParkD->SP_clean"]["point"], p7a["transfer"]["SP_clean->ParkD (A0)" if d == dirs[0] else "ParkD->SP_clean"]["CI"])]
    for arm, lab in (("FT-base", "Fine-tuned ResNet-18, FT-base"), ("FT-aug", "Fine-tuned ResNet-18, FT-aug")):
        x = p7b["directions"][d][arm]; out.append((lab, "seed", x, None))
    for arm, lab in (("source_only_MLP", "Source-only MLP"), ("DANN", "DANN (transductive)")):
        x = p7c["directions"][d][arm]; out.append((lab, "seed", x, None))
    out.append(("Hand-crafted features + LR", "det", p6[d]["point"], p6[d]["CI"])); return out
fig, axs = plt.subplots(1, 2, figsize=(7.5, 4.2), sharey=True); cols = {dirs[0]: OK["blue"], dirs[1]: OK["verm"]}
for mi, (met, xl) in enumerate((("bacc", "Balanced accuracy (fraction)"), ("auc", "AUROC (fraction)"))):
    ax = axs[mi]; ylabels = []
    for di, d in enumerate(dirs):
        for ri, (lab, kind, x, ci) in enumerate(rows(d)):
            yv = ri + (0.18 if di == 0 else -0.18)
            if kind == "det": errbar(ax, yv, x[met], ci[met], cols[d], "o")
            else:
                ens = x["seed_averaged_scores"]; errbar(ax, yv, ens["point"][met], ens["CI"][met], cols[d], "s")
                if met == "bacc": m, s = x["mean_bacc"], x["seed_SD_bacc"]
                else:
                    m = x["mean_auc"]; s = x.get("seed_SD_auc", float(np.std([q["auc"] for q in x["per_seed"]], ddof=1)))
                ax.plot([m - s, m + s], [yv - 0.07, yv - 0.07], color=cols[d], lw=0.9, ls=":"); ax.plot(m, yv - 0.07, "D", color=cols[d], mfc="white", ms=3.5)
            if di == 0: ylabels.append(lab)
    ax.axvline(0.5, color=OK["grey"], lw=0.8, ls="--"); ax.set_xlabel(xl); ax.set_xlim(0.2, 1.0)
    ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels)
    if mi == 0: ax.invert_yaxis()  # shared y: invert once
    ax.text(0.01, 1.01, "AB"[mi], transform=ax.transAxes, fontweight="bold", fontsize=10)
from matplotlib.lines import Line2D
hd = [Line2D([], [], color=OK["blue"], marker="o", label="SP_clean → ParkD"), Line2D([], [], color=OK["verm"], marker="o", label="ParkD → SP_clean"),
      Line2D([], [], color="k", marker="o", ls="", label="deterministic point, 95% cluster CI"), Line2D([], [], color="k", marker="s", ls="", label="ensemble of 10 seeds, 95% cluster CI"),
      Line2D([], [], color="k", marker="D", mfc="white", ls=":", label="per-seed mean ± seed SD (not a CI)")]
fig.legend(handles=hd, loc="lower center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.55, -0.08)); fig.tight_layout()
save(fig, "Fig4", {"files": ["results/P2_transfer.json cells/<dir>/point, CI", "results/P7a_vit.json transfer/<dir>/point, CI", "results/P7b_finetune.json directions/<dir>/<arm>/mean_bacc, seed_SD_bacc, mean_auc, seed_SD_auc, seed_averaged_scores",
                           "results/P7c_dann.json directions/<dir>/<arm>/mean_bacc, seed_SD_bacc, mean_auc, per_seed (AUROC SD = results/Q1_derived.json), seed_averaged_scores", "results/P6_handcrafted.json <dir>/point, CI"]})

# ---------------------------------------------------------------- Fig5 threshold vs ranking, SP_clean->ParkD frozen ResNet-18
SP, P = pc.S("SP_clean"), pc.S("ParkD"); rgb = lambda rr: pc.feats(rr, "rgb", pc.load)
d5, s = pc.transfer(rgb(SP), SP, rgb(P), P); yP = pc.y_of(P); c0 = p2["SP_clean->ParkD"]
CHECK["Fig5_scores_reproduce_P2"] = {"bacc": d5["point"]["bacc"], "P2_bacc": c0["point"]["bacc"], "auc": d5["point"]["auc"], "P2_auc": c0["point"]["auc"],
                                     "equal": bool(abs(d5["point"]["bacc"] - c0["point"]["bacc"]) < 1e-12 and abs(d5["point"]["auc"] - c0["point"]["auc"]) < 1e-12)}
lg = np.log10(np.clip(s, 1e-12, 1)); fig, ax = plt.subplots(figsize=(7.5, 3.0)); rng = np.random.default_rng(0)
for lab, nm, col, yy in ((0, "HC", OK["sky"], 1), (1, "PD", OK["verm"], 0)):
    v = lg[yP == lab]; ax.scatter(v, yy + rng.uniform(-0.18, 0.18, len(v)), s=10, color=col, alpha=0.8, edgecolor="none", label=f"{nm} (n = {len(v)} images)")
for t, nm, ls in ((0.5, "0.5", "-"), (c0["source_oof_threshold"]["t"], "source-OOF (Youden on SP_clean OOF)", "--"), (c0["oracle_threshold"]["t"], "oracle on ParkD (not a valid estimate)", ":")):
    ax.axvline(np.log10(t), color="k", ls=ls, lw=1, label=f"threshold: {nm}")
ax.set_yticks([0, 1]); ax.set_yticklabels(["PD", "HC"]); ax.set_xlabel("Predicted P(PD), log10 scale (unitless)"); ax.set_ylabel("True class")
ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0)); fig.tight_layout()
save(fig, "Fig5", {"scores": "deterministic pc.transfer(SP_clean rgb -> ParkD rgb), checked against results/P2_transfer.json cells/SP_clean->ParkD/point (results/Q5_figure_checks.json)",
                   "thresholds": "results/P2_transfer.json cells/SP_clean->ParkD/source_oof_threshold/t, oracle_threshold/t"})

# ---------------------------------------------------------------- Fig6 guide-region panel
p3, p5 = J("P3_seedpooled.json"), J("P5_guide_region.json")
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.2), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axs[0]; xs = np.arange(3); w = 0.18
for bi, (nm, getter, col) in enumerate((("ResNet-18", lambda k: p3["decomposition"][k], OK["blue"]), ("ViT-B/16", lambda k: p7a["within"][{"rgb": "SP_clean_rgb", "draw": "SP_clean_draw", "templ": "SP_clean_templ"}[k]], OK["orange"]))):
    for xi, k in enumerate(("rgb", "draw", "templ")):
        e = getter(k); pt, ci = e["seed_mean_pooled_oof"]["bacc"], e["seed_pooled_CI"]["bacc"]; xv = xi + (bi - 0.5) * 2 * w
        ax.plot([xv, xv], ci, color=col, lw=1.4); ax.plot(xv, pt, "o", color=col, ms=5, label=nm if xi == 0 else None)
ax.set_xticks(xs); ax.set_xticklabels(["full image", "drawing-only", "template-only"]); ax.set_ylabel("Within-SP_clean bal. accuracy (fraction)", fontsize=7); ax.set_ylim(0.7, 1.0)
ax.legend(frameon=False, fontsize=7); ax.text(-0.25, 1.04, "A", transform=ax.transAxes, fontweight="bold", fontsize=10)
ax = axs[1]; arms = ["A0", "A1", "A2", "A3", "A4"]
lab = {"A0": "A0 rgb→rgb", "A1": "A1 rgb→bin", "A2": "A2 bin→bin", "A3": "A3 draw→bin", "A4": "A4 templ→bin"}
for i, a in enumerate(arms):
    e = p5["arms"][a]; ax.plot([i, i], e["CI"]["bacc"], color=OK["green"], lw=1.4); ax.plot(i, e["point"]["bacc"], "o", color=OK["green"], ms=5)
ax.axhline(0.5, color=OK["grey"], ls="--", lw=0.8); ax.set_xticks(range(5)); ax.set_xticklabels([lab[a] for a in arms], rotation=25, ha="right")
ax.set_ylabel("SP_clean → ParkD bal. accuracy (fraction)", fontsize=7); ax.set_ylim(0.3, 0.8); ax.text(-0.25, 1.04, "B", transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.tight_layout()
save(fig, "Fig6", {"A": "results/P3_seedpooled.json decomposition/{rgb,draw,templ}/seed_mean_pooled_oof/bacc, seed_pooled_CI/bacc; results/P7a_vit.json within/SP_clean_{rgb,draw,templ}/same keys",
                   "B": "results/P5_guide_region.json arms/A0..A4/point/bacc, CI/bacc"})

# ---------------------------------------------------------------- Fig7 separability vs nulls
p4 = J("P4_separability.json"); nl = p4["c_null_references"]
fig, ax = plt.subplots(figsize=(7.5, 3.0)); rng = np.random.default_rng(1)
groups = [("SP_clean random halves\n(drawing-only, 10 splits)", nl["SP_clean_halves_draw"]["per_split"]), ("ParkD random halves\n(bin, 10 splits)", nl["ParkD_halves_bin"]["per_split"]),
          ("site-label permutation\n(200 permutations)", nl["site_permutation_SPclean_draw_vs_ParkD_bin"]["values"])]
for i, (nm, v) in enumerate(groups):
    v = np.array(v); ax.scatter(v, i + rng.uniform(-0.2, 0.2, len(v)), s=8, color=OK["grey"], alpha=0.7, edgecolor="none", label="null value" if i == 0 else None)
obs = [("SP_clean draw vs ParkD bin, all images", p4["a_SPclean_draw_vs_ParkD_bin"]["all"], OK["verm"], "o"), ("same, controls only", p4["a_SPclean_draw_vs_ParkD_bin"]["controls_only"], OK["blue"], "s"),
       ("HandPD HC vs NH_new HC (drawing-only)", p4["b_HandPD_HC_vs_NH_new_HC_draw"], OK["green"], "^")]
for k, (nm, e, col, mk) in enumerate(obs):
    yv = 3.1 + 0.3 * k; ax.plot(e["seed_pooled_CI"], [yv, yv], color=col, lw=1.4); ax.plot(e["seed_mean_pooled_oof_bacc"], yv, mk, color=col, ms=5, label=f"observed: {nm}")
ax.axvline(0.5, color=OK["grey"], ls="--", lw=0.8); ax.set_yticks([0, 1, 2, 3.4]); ax.set_yticklabels([g[0] for g in groups] + ["observed (seed-pooled 95% CI)"], fontsize=7)
ax.set_xlabel("Grouped separability, balanced accuracy (fraction)"); ax.set_xlim(0.35, 1.02)
ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0)); fig.tight_layout()
save(fig, "Fig7", {"nulls": "results/P4_separability.json c_null_references/{SP_clean_halves_draw,ParkD_halves_bin}/per_split, site_permutation_SPclean_draw_vs_ParkD_bin/values",
                   "observed": "results/P4_separability.json a_SPclean_draw_vs_ParkD_bin/{all,controls_only}, b_HandPD_HC_vs_NH_new_HC_draw: seed_mean_pooled_oof_bacc, seed_pooled_CI"})

# ---------------------------------------------------------------- S1 (existing S_examples.png) and S2 (within-ladder synthetic shift)
im = Image.open(os.path.join(pc.FIG, "S_examples.png")).convert("RGB"); t = os.path.join(OUTD, "S1_Fig.tif")
im.save(t, format="TIFF", compression="tiff_lzw", dpi=(DPI, DPI)); im.save(os.path.join(OUTD, "S1_Fig.png"))
SRC["S1_Fig"] = {"sources": {"file": "figures/S_examples.png (P1)", "note": f"converted without resampling; {im.size[0]}x{im.size[1]} px tagged {DPI} ppi"}, "size_MB": round(os.path.getsize(t) / 1e6, 2), "pixels": im.size, "dpi": [DPI, DPI]}
p8 = J("P8_h1_reanalysis.json")["a_within_ladder"]; ks = list(p8)
fig, axs = plt.subplots(2, 4, figsize=(7.5, 4.2), sharex=True, sharey=True)
for ax, k in zip(axs.flat, ks):
    e = p8[k]; s_, d_ = np.array(e["sep"]), np.array(e["delta_bacc_seed0"]); col = OK["blue"] if e["role"].startswith("H1") else OK["orange"]
    ax.plot(s_, d_, "-", color=col, lw=0.8); ax.scatter(s_, d_, c=np.arange(len(s_)), cmap="cividis", s=14, zorder=3)
    ax.axhline(0, color=OK["grey"], lw=0.6, ls="--"); ax.text(0.03, 0.06, f"{k}\nρ = {e['rho']:.2f}" + ("" if e["role"].startswith("H1") else "\n(negative control)"), transform=ax.transAxes, fontsize=6.5)
fig.supxlabel("Separability of shifted vs original images, balanced accuracy (fraction)", fontsize=8)
fig.supylabel("Δ balanced accuracy vs level 0 (fraction)", fontsize=8); fig.tight_layout()
save(fig, "S2_Fig", {"file": "results/P8_h1_reanalysis.json", "keys": "a_within_ladder/<ladder>/sep, delta_bacc_seed0, rho, role; point colour = shift level 0-6"})
json.dump({"checks": CHECK, "figures": SRC, "convergence_warnings": pc.CW[0]}, open(os.path.join(R, "Q5_figure_checks.json"), "w"), indent=1, default=str)
F = ["# Figure sources (run 10, Q5)", "", "All figures: matplotlib only, Okabe-Ito colour-blind-safe palette (cividis for heatmaps), no titles inside the images, TIFF with LZW compression at 400 ppi plus PNG previews, in `figures/paper/`. Generated by `scripts/q5_figures.py`. Fig1 (block diagram) is the authors' and is not produced here.", "",
     "| Figure | File | Size (MB) | Pixels | Source JSON keys |", "|---|---|---|---|---|"]
for k, v in SRC.items():
    srcs_ = v["sources"]; s_txt = "; ".join(f"{a}: {b if not isinstance(b, (list, dict)) else json.dumps(b)}" for a, b in srcs_.items()) if isinstance(srcs_, dict) else str(srcs_)
    F.append(f"| {k} | `figures/paper/{k}.tif` | {v['size_MB']} | {v['pixels'][0]} × {v['pixels'][1]} | {s_txt.replace('|', '/')} |")
F += ["", f"Fig5 scores reproduce P2 exactly: {CHECK['Fig5_scores_reproduce_P2']['equal']} (`results/Q5_figure_checks.json`).",
      "", "Fig2 is named `Fig2_DO_NOT_SUBMIT_licence_unclear` because Q4 found no licence that allows CC BY republication for HandPD, NewHandPD or ParkD (`LICENSES_FOUND.md`)." if not fig2_ok else ""]
open(os.path.join(DOC, "FIGURE_SOURCES.md"), "w", encoding="utf-8").write("\n".join(F) + "\n"); print("CW", pc.CW[0])
