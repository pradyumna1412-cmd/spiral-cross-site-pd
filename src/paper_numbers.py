"""Q1 canonical paper numbers (no new computation). One value per quantity, each with its JSON path and key.
Reads the results JSONs in OUT_DIR. Writes OUT_DIR/Q1_derived.json (seed SDs from stored per-seed lists only), OUT_DIR/paper_numbers.json, OUT_DIR/PAPER_NUMBERS.md."""
import os, json
import numpy as np
import common as pc
ANA = os.path.dirname(pc.RES); R = pc.RES
PFX = os.path.basename(pc.RES) + "/"  # display prefix of result paths
DOC = pc.RES  # where paper_numbers.json / PAPER_NUMBERS.md are written
_cache = {}
def J(rel):
    if rel not in _cache: _cache[rel] = json.load(open(os.path.join(ANA, rel)))
    return _cache[rel]
def g(rel, *keys):
    x = J(rel)
    for k in keys: x = x[k]
    return x
def src(rel, *keys): return {"file": rel.replace("\\", "/"), "key": "/".join(str(k) for k in keys)}
P = lambda n: f"{PFX}{n}.json"
E = []  # entries
def add(group, qid, quantity, definition, **vals):
    E.append({"group": group, "id": qid, "quantity": quantity, "definition": definition, **vals})

# ---------------------------------------------------------------- derived seed SDs (from stored per-seed lists only)
D = {"note": "Seed SDs (ddof=1) computed from per-seed values stored in the cited JSONs; no model was refitted.", "values": {}}
def sd_of(name, rel, *keys, field=None):
    v = g(rel, *keys); v = [x[field] for x in v] if field else v
    D["values"][name] = {"seed_SD": float(np.std(v, ddof=1)), "n_seeds": len(v), "from": src(rel, *keys) | ({"field": field} if field else {})}
for a in ("rgb-templ", "rgb-draw", "templ-draw"):
    sd_of(f"P3/decomposition/{a}/d_bacc", P("P3_seedpooled"), "decomposition", a, "per_seed_d_bacc")
sd_of("P5/overlap_ii_concat_minus_draw/d_bacc", P("P5_guide_region"), "overlap_ii_concat_minus_draw", "per_seed_d_bacc")
for dr in ("SP_clean->ParkD", "ParkD->SP_clean"):
    for arm in ("source_only_MLP", "DANN"):
        sd_of(f"P7c/{dr}/{arm}/auc", P("P7c_dann"), "directions", dr, arm, "per_seed", field="auc")
json.dump(D, open(os.path.join(R, "Q1_derived.json"), "w"), indent=1)
DV = lambda name: (D["values"][name]["seed_SD"], {"file": f"{PFX}Q1_derived.json", "key": f"values/{name}/seed_SD"})

# ---------------------------------------------------------------- confirmatory T1-T6 (P9)
p9 = P("P9_holm"); p2 = P("P2_transfer")
ci_extra = {"T1": (p2, ("cells", "SP_clean->ParkD", "CI", "bacc")), "T6": (p2, ("cells", "ParkD->NH_ddp", "CI", "auc"))}
for t in ("T1", "T2", "T3", "T4", "T5", "T6"):
    T = g(p9, "tests", t)
    v = {"point": T["point"], "point_src": src(p9, "tests", t, "point"),
         "p": T["p_display"], "p_src": src(p9, "tests", t, "p"), "p_holm": T["p_holm_display"], "p_holm_src": src(p9, "tests", t, "p_holm"),
         "rejects": T["rejects_at_0.05"]}
    if "CI95" in T: v.update(CI=T["CI95"], CI_src=src(p9, "tests", t, "CI95"), CI_def="10,000-draw cluster bootstrap (P9)")
    else:
        f, k = ci_extra[t]; v.update(CI=g(f, *k), CI_src=src(f, *k), CI_def="2000-draw cluster bootstrap (P2); the test itself is a 10,000-permutation test")
    add("Confirmatory (Holm across T1-T6)", t, T["what"], "P9 estimate; Holm-adjusted p", **v)
add("Confirmatory (Holm across T1-T6)", "T2.within", "T2 within-SP_clean component", "seed-mean pooled-OOF bacc (same as the within-site rule)",
    point=g(p9, "tests", "T2", "within_point"), point_src=src(p9, "tests", "T2", "within_point"))

# ---------------------------------------------------------------- within-site CV numbers
WDEF = "point = mean over seeds 0-4 of per-seed pooled-OOF bacc (AUROC likewise); CI = seed-pooled 2000-draw cluster bootstrap; seed SD = SD over seeds of the per-fold-mean bacc (locked definition, as stored in P3)"
def within(qid, quantity, rel, *keys):
    w = g(rel, *keys)
    add("Within-site (CV, seeds 0-4)", qid, quantity, WDEF,
        point=w["seed_mean_pooled_oof"]["bacc"], point_src=src(rel, *keys, "seed_mean_pooled_oof", "bacc"),
        CI=w["seed_pooled_CI"]["bacc"], CI_src=src(rel, *keys, "seed_pooled_CI", "bacc"),
        auc=w["seed_mean_pooled_oof"]["auc"], auc_src=src(rel, *keys, "seed_mean_pooled_oof", "auc"),
        auc_CI=w["seed_pooled_CI"]["auc"], auc_CI_src=src(rel, *keys, "seed_pooled_CI", "auc"),
        seed_SD=w["seed_SD"], seed_SD_src=src(rel, *keys, "seed_SD"))
p3 = P("P3_seedpooled")
for ds in ("SP_clean", "HandPD", "NH_ddp", "ParkD"): within(f"W.{ds}", f"within {ds}, ResNet-18 rgb", p3, "within", ds)
within("W.SP_clean.draw", "within SP_clean, drawing-only, ResNet-18", p3, "decomposition", "draw")
within("W.SP_clean.templ", "within SP_clean, template-only, ResNet-18", p3, "decomposition", "templ")
p5 = P("P5_guide_region")
within("W.SP_clean.bin", "within SP_clean, bin, ResNet-18", p5, "within_SP_clean", "bin")
within("W.SP_clean.concat", "within SP_clean, [templ, draw] concatenated, ResNet-18", p5, "within_SP_clean", "concat_templ_draw")
p7a = P("P7a_vit")
for k, q in (("SP_clean_rgb", "within SP_clean, ViT-B/16 rgb"), ("SP_clean_draw", "within SP_clean, drawing-only, ViT-B/16"),
             ("SP_clean_templ", "within SP_clean, template-only, ViT-B/16"), ("ParkD_rgb", "within ParkD, ViT-B/16 rgb")):
    within(f"W.vit.{k}", q, p7a, "within", k)
p6 = P("P6_handcrafted")
within("W.hand.SP_clean", "within SP_clean, six site-agnostic hand-crafted features", p6, "within_SP_clean")
within("W.hand.ParkD", "within ParkD, six site-agnostic hand-crafted features", p6, "within_ParkD")
within("W.B5", "within SP_clean, old B5 hand-crafted set (includes guide features)", p6, "old_B5_within_SP_clean")
PDEF = "point = mean over seeds of the paired per-seed pooled-OOF difference; CI = seed-pooled paired cluster bootstrap (2000 draws); seed SD from stored per-seed differences"
def pdiff(qid, quantity, rel, keys, sdname):
    w = g(rel, *keys); sd, sds = DV(sdname)
    add("Within-site paired differences (CV, seeds 0-4)", qid, quantity, PDEF,
        point=w["point_seed_mean"]["d_bacc"], point_src=src(rel, *keys, "point_seed_mean", "d_bacc"),
        CI=w["seed_pooled_CI"]["d_bacc"], CI_src=src(rel, *keys, "seed_pooled_CI", "d_bacc"),
        d_auc=w["point_seed_mean"]["d_auc"], d_auc_src=src(rel, *keys, "point_seed_mean", "d_auc"),
        d_auc_CI=w["seed_pooled_CI"]["d_auc"], d_auc_CI_src=src(rel, *keys, "seed_pooled_CI", "d_auc"), seed_SD=sd, seed_SD_src=sds)
for a, q in (("rgb-draw", "full - drawing-only"), ("templ-draw", "template-only - drawing-only")):  # full - template-only is T3 (P9, 10,000 draws)
    pdiff(f"D.{a}", q + ", ResNet-18, SP_clean", p3, ("decomposition", a), f"P3/decomposition/{a}/d_bacc")
pdiff("D.concat-draw", "[templ, draw] - drawing-only, ResNet-18, SP_clean", p5, ("overlap_ii_concat_minus_draw",), "P5/overlap_ii_concat_minus_draw/d_bacc")

# ---------------------------------------------------------------- transfer cells (deterministic point + 2000-draw cluster CI)
TDEF = "one deterministic fit on the whole source, scored on the whole target, threshold 0.5; CI = 2000-draw cluster bootstrap over target clusters; no seed SD exists"
def cell(qid, quantity, rel, *keys):
    c = g(rel, *keys)
    v = dict(point=c["point"]["bacc"], point_src=src(rel, *keys, "point", "bacc"), CI=c["CI"]["bacc"], CI_src=src(rel, *keys, "CI", "bacc"),
             auc=c["point"]["auc"], auc_src=src(rel, *keys, "point", "auc"), auc_CI=c["CI"]["auc"], auc_CI_src=src(rel, *keys, "CI", "auc"))
    if "n_test" in c: v.update(test_PD_HC_clusters=[c["n_test"]["PD_clusters"], c["n_test"]["HC_clusters"]], test_src=src(rel, *keys, "n_test"))
    if "underpowered" in c: v.update(underpowered=c["underpowered"])
    if "permutation" in c: v.update(p_perm_bacc=c["permutation"]["p_bacc"], p_perm_auc=c["permutation"]["p_auc"], p_perm_src=src(rel, *keys, "permutation"))
    add("Transfer (deterministic)", qid, quantity, TDEF, **v)
for k in g(p2, "cells"): cell(f"T.{k}", f"{k}, ResNet-18 rgb", p2, "cells", k)
for a in ("A0", "A1", "A2", "A3", "A4", "R3"): cell(f"T.P5.{a}", f"P5 arm {a}", p5, "arms", a)
for k in ("SP_clean->ParkD", "ParkD->SP_clean"): cell(f"T.hand.{k}", f"{k}, hand-crafted features", p6, k)
for k in g(p7a, "transfer"): cell(f"T.vit.{k}", f"{k}, ViT-B/16", p7a, "transfer", k)
c = g(p2, "cells", "SP_clean->ParkD")
for m in ("sens", "spec", "ece"):
    add("Transfer (deterministic)", f"T.SP_clean->ParkD.{m}", f"SP_clean->ParkD {m}", TDEF, point=c["point"][m], point_src=src(p2, "cells", "SP_clean->ParkD", "point", m),
        CI=c["CI"][m], CI_src=src(p2, "cells", "SP_clean->ParkD", "CI", m))
for k in ("A3-A2", "A3-A0", "A2-A0"):
    for m in ("bacc", "auc"):
        if (k, m) == ("A3-A2", "bacc"): continue  # this is T5 (P9, 10,000 draws)
        x = g(p5, "paired", k, m)
        add("Transfer paired differences", f"TP.P5.{k}.{m}", f"P5 {k} ({m})", "paired cluster bootstrap on identical ParkD rows, 2000 draws",
            point=x["point"], point_src=src(p5, "paired", k, m, "point"), CI=x["CI"], CI_src=src(p5, "paired", k, m, "CI"))

# ---------------------------------------------------------------- separabilities (seed-pooled, seeds 0-4)
SDEF = "grouped separability, StratifiedGroupKFold(5) seeds 0-4; point = mean over seeds of per-seed pooled-OOF bacc; CI = seed-pooled 2000-draw cluster bootstrap within site; seed SD of the per-fold-mean value"
def sepn(qid, quantity, rel, *keys):
    s = g(rel, *keys)
    add("Separability (seeds 0-4)", qid, quantity, SDEF, point=s["seed_mean_pooled_oof_bacc"], point_src=src(rel, *keys, "seed_mean_pooled_oof_bacc"),
        CI=s["seed_pooled_CI"], CI_src=src(rel, *keys, "seed_pooled_CI"), seed_SD=s["seed_SD"], seed_SD_src=src(rel, *keys, "seed_SD"))
for k in g(p3, "separability_rgb"): sepn(f"S.rgb.{k}", f"{k}, ResNet-18 rgb", p3, "separability_rgb", k)
p4 = P("P4_separability")
sepn("S.P4a.all", "SP_clean draw vs ParkD bin, all images", p4, "a_SPclean_draw_vs_ParkD_bin", "all")
sepn("S.P4a.controls", "SP_clean draw vs ParkD bin, controls only", p4, "a_SPclean_draw_vs_ParkD_bin", "controls_only")
sepn("S.P4b", "HandPD HC vs NH_new HC, drawing-only", p4, "b_HandPD_HC_vs_NH_new_HC_draw")
sepn("S.vit.SP_clean_HC_vs_ParkD_HC", "SP_clean HC vs ParkD HC, ViT-B/16 rgb", p7a, "separability_SP_clean_HC_vs_ParkD_HC")
for k in ("SP_clean_halves_draw", "ParkD_halves_bin"):
    add("Separability nulls", f"N.{k}", f"null: {k} (10 splits)", "mean of 10 random within-class cluster half splits", point=g(p4, "c_null_references", k, "mean"),
        point_src=src(p4, "c_null_references", k, "mean"))
sp = g(p4, "c_null_references", "site_permutation_SPclean_draw_vs_ParkD_bin")
add("Separability nulls", "N.site_perm", "site-label permutation null (200 permutations)", "null mean; maximum; p = (1 + #null >= observed)/201",
    point=sp["mean"], point_src=src(p4, "c_null_references", "site_permutation_SPclean_draw_vs_ParkD_bin", "mean"), max=sp["max"], p=sp["p"])

# ---------------------------------------------------------------- fine-tuning and DANN
FDEF = "primary: mean over 10 seeds of per-seed bacc/AUROC +/- seed SD; secondary: ensemble of 10 seeds (seed-averaged scores) with 2000-draw cluster CI"
p7b, p7c = P("P7b_finetune"), P("P7c_dann")
for dr in ("SP_clean->ParkD", "ParkD->SP_clean"):
    for arm in ("FT-base", "FT-aug"):
        k = ("directions", dr, arm); x = g(p7b, *k)
        add("Fine-tuning and DANN", f"F.{dr}.{arm}", f"{dr}, ResNet-18 {arm}", FDEF,
            point=x["mean_bacc"], point_src=src(p7b, *k, "mean_bacc"), seed_SD=x["seed_SD_bacc"], seed_SD_src=src(p7b, *k, "seed_SD_bacc"),
            auc=x["mean_auc"], auc_src=src(p7b, *k, "mean_auc"), auc_seed_SD=x["seed_SD_auc"], auc_seed_SD_src=src(p7b, *k, "seed_SD_auc"),
            ensemble_bacc=x["seed_averaged_scores"]["point"]["bacc"], ensemble_bacc_CI=x["seed_averaged_scores"]["CI"]["bacc"],
            ensemble_auc=x["seed_averaged_scores"]["point"]["auc"], ensemble_auc_CI=x["seed_averaged_scores"]["CI"]["auc"],
            ensemble_src=src(p7b, *k, "seed_averaged_scores"))
    for dd in ("FT-aug-frozen", "FT-base-frozen", "FT-aug-FT-base"):
        k = ("directions", dr, dd); x = g(p7b, *k)
        add("Fine-tuning and DANN", f"F.{dr}.{dd}", f"{dr}, {dd} (ensemble of 10 seeds vs deterministic frozen LR)", "paired cluster bootstrap, 2000 draws, on seed-averaged scores",
            point=x["bacc"]["point"], point_src=src(p7b, *k, "bacc", "point"), CI=x["bacc"]["CI"], CI_src=src(p7b, *k, "bacc", "CI"),
            d_auc=x["auc"]["point"], d_auc_CI=x["auc"]["CI"], d_auc_src=src(p7b, *k, "auc"))
    for arm in ("source_only_MLP", "DANN"):
        k = ("directions", dr, arm); x = g(p7c, *k); sd, sds = DV(f"P7c/{dr}/{arm}/auc")
        add("Fine-tuning and DANN", f"F.{dr}.{arm}", f"{dr}, {arm} (transductive)", FDEF,
            point=x["mean_bacc"], point_src=src(p7c, *k, "mean_bacc"), seed_SD=x["seed_SD_bacc"], seed_SD_src=src(p7c, *k, "seed_SD_bacc"),
            auc=x["mean_auc"], auc_src=src(p7c, *k, "mean_auc"), auc_seed_SD=sd, auc_seed_SD_src=sds,
            ensemble_bacc=x["seed_averaged_scores"]["point"]["bacc"], ensemble_bacc_CI=x["seed_averaged_scores"]["CI"]["bacc"],
            ensemble_auc=x["seed_averaged_scores"]["point"]["auc"], ensemble_auc_CI=x["seed_averaged_scores"]["CI"]["auc"],
            ensemble_src=src(p7c, *k, "seed_averaged_scores"))
    k = ("directions", dr, "DANN_minus_source_only (primary reading)"); x = g(p7c, *k)
    add("Fine-tuning and DANN", f"F.{dr}.DANN-source_only", f"{dr}, DANN - source-only (ensemble of 10 seeds)", "paired cluster bootstrap, 2000 draws, on seed-averaged scores",
        point=x["bacc"]["point"], point_src=src(p7c, *k, "bacc", "point"), CI=x["bacc"]["CI"], CI_src=src(p7c, *k, "bacc", "CI"),
        d_auc=x["auc"]["point"], d_auc_CI=x["auc"]["CI"], d_auc_src=src(p7c, *k, "auc"))

_rr = os.path.join(R, "Q7_dann_rerun.json")
if os.path.exists(_rr):  # run 10 Q7: the clean-clone rerun of P7c differs (GPU nondeterminism)
    _q = json.load(open(_rr))["directions"]
    for e in E:
        if e["group"] == "Fine-tuning and DANN" and ("DANN" in e["id"] or "source_only" in e["id"]):
            dr = e["id"].split(".")[1]; d = _q[dr]["DANN_minus_source_only"]["bacc"]
            e["note"] = (f"UNSTABLE across runs: a clean-clone rerun gave DANN - source-only {d['rerun']['point']:.3f} [{d['rerun']['CI'][0]:.3f}, {d['rerun']['CI'][1]:.3f}] "
                         f"(original {d['original']['point']:.3f}); see {PFX}Q7_dann_rerun.json")
# ---------------------------------------------------------------- H1 (P8)
p8 = P("P8_h1_reanalysis")
add("Synthetic shift H1 (descriptive)", "H1.pooled", "pooled 42-point Spearman rho (separability vs delta bacc)", "point from the synthetic-shift ladders (synthetic_shift.py); CI = refit cluster bootstrap, 2000 draws (P8 c2; 9 ConvergenceWarnings, DEAD_ENDS 10)",
    point=g(p8, "pooled_rho_42_point_estimate", "rho_sep_vs_delta_bacc"), point_src=src(p8, "pooled_rho_42_point_estimate", "rho_sep_vs_delta_bacc"),
    CI=g(p8, "c2_refit_bootstrap", "CI95"), CI_src=src(p8, "c2_refit_bootstrap", "CI95"))

# ---------------------------------------------------------------- superseded and definition differences vs 07_LOCKED_NUMBERS.md
HAVE07 = False; DIFF, SUP = [], []  # the comparison with the earlier locked-numbers file is not part of the release
OUT = {"spec": "canonical paper numbers", "rules": {"confirmatory": "P9 10,000-draw estimates, CIs, p, Holm p", "within": WDEF, "transfer": TDEF, "separability": SDEF, "finetune_dann": FDEF},
       "entries": E, "differences_vs_07": DIFF, "superseded": SUP}
json.dump(OUT, open(os.path.join(DOC, "paper_numbers.json"), "w"), indent=1, default=float)

# ---------------------------------------------------------------- PAPER_NUMBERS.md
f3 = lambda x: "n/a" if x is None else (f"{x:.3f}" if isinstance(x, (int, float)) else str(x))
ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"
L = ["# Paper numbers (run 10, Q1)", "", "One value per quantity. Every value comes from the JSON path and key in its row (paths relative to the release root). Generated by `src/paper_numbers.py`; machine-readable copy `paper_numbers.json`. No new computation, except seed SDs of stored per-seed lists (`Q1_derived.json`).", "",
     "## Definitions", ""]
for k, v in OUT["rules"].items(): L.append(f"- **{k}:** {v}.")
groups = []
for e in E:
    if e["group"] not in groups: groups.append(e["group"])
for gname in groups:
    L += ["", f"## {gname}", "", "| id | quantity | value | other | source (point) |", "|---|---|---|---|---|"]
    for e in [x for x in E if x["group"] == gname]:
        val = f3(e["point"]) + (f" {ci(e['CI'])}" if "CI" in e else "") + (f", seed SD {f3(e['seed_SD'])}" if "seed_SD" in e else "")
        oth = []
        if "p" in e and "p_holm" in e: oth.append(f"p {e['p']}, Holm {e['p_holm']}, rejects {e['rejects']}")
        if "auc" in e: oth.append(f"AUROC {f3(e['auc'])}" + (f" {ci(e['auc_CI'])}" if "auc_CI" in e else "") + (f", seed SD {f3(e['auc_seed_SD'])}" if "auc_seed_SD" in e else ""))
        if "d_auc" in e: oth.append(f"ΔAUROC {f3(e['d_auc'])} {ci(e['d_auc_CI'])}")
        if "ensemble_bacc" in e: oth.append(f"ensemble of 10 seeds: bacc {f3(e['ensemble_bacc'])} {ci(e['ensemble_bacc_CI'])}, AUROC {f3(e['ensemble_auc'])} {ci(e['ensemble_auc_CI'])}")
        if "test_PD_HC_clusters" in e: oth.append(f"test PD/HC clusters {e['test_PD_HC_clusters'][0]}/{e['test_PD_HC_clusters'][1]}" + (", underpowered" if e.get("underpowered") else ""))
        if "p_perm_bacc" in e: oth.append(f"perm p bacc {f3(e['p_perm_bacc'])}, AUROC {f3(e['p_perm_auc'])}")
        if "max" in e: oth.append(f"max {f3(e['max'])}, p {f3(e['p'])}")
        if "CI_def" in e: oth.append(f"CI: {e['CI_def']}")
        if "note" in e: oth.append(f"**{e['note']}**")
        s = e["point_src"]; L.append(f"| {e['id']} | {e['quantity']} | {val} | {'; '.join(oth)} | `{s['file']}` : `{s['key']}` |")
if HAVE07: L += ["", "## Values whose definition differs between 07_LOCKED_NUMBERS.md and this file", "", "| quantity | 07 value | 10 value | difference in definition | 07 source | 10 source |", "|---|---|---|---|---|---|"]
for d in DIFF:
    def fm(x): return f3(x["point"]["value"]) + (f" {ci(x['CI']['value'])}" if "CI" in x else "")
    L.append(f"| {d['quantity']} | {fm(d['07'])} | {fm(d['10'])} | {d['why']} | `{d['07']['point']['src']['file']}` : `{d['07']['point']['src']['key']}` | `{d['10']['point']['src']['file']}` : `{d['10']['point']['src']['key']}` |")
if HAVE07: L += ["", "Transfer cells, ParkD codes and data-integrity counts have the same definition in 07 and here and reproduce to 3 dp (`P0_reproduce.json`, `P2_transfer.json`).",
      "", "## Superseded (do not use)", "", "| quantity | value | CI | replaced by | source |", "|---|---|---|---|---|"]
for s in SUP: L.append(f"| {s['quantity']} | {f3(s['value']['value'])} | {ci(s['CI']['value'])} | {s['replaced_by']} | `{s['value']['src']['file']}` : `{s['value']['src']['key']}` |")
open(os.path.join(DOC, "PAPER_NUMBERS.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print(len(E), "entries;", len(DIFF), "differences;", len(SUP), "superseded")
