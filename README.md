# Cross-site transfer of spiral-drawing Parkinson's screening: analysis code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23946104.svg)](https://doi.org/10.5281/zenodo.23946104)

Archived on Zenodo. Concept DOI (all versions): [10.5281/zenodo.23946104](https://doi.org/10.5281/zenodo.23946104). The concept DOI always resolves to the latest version. Version DOI for v1.0.0: [10.5281/zenodo.23946106](https://doi.org/10.5281/zenodo.23946106); the version DOI of each later release is listed on the Zenodo record.

v1.1.1 adds `restore/rebuild_conv.py` and `results/restore/rebuild.json`, the source of the Table 5 intervals and the ParkD code-removal ranges. v1.1.0 adds the restore-stage scripts and results (`src/restore/`, `results/restore/`) behind the harmonisation table, the template robustness checks, the EfficientNet-B0 replication, the random-halves separability, the Grad-CAM border check and the audit protocol output, and maps the README to the current manuscript.

## Purpose

This repository reproduces the analyses of the paper: frozen ImageNet features plus a locked logistic-regression classifier, evaluated within and across three spiral-drawing datasets (HandPD, NewHandPD, ParkD).

Every split, bootstrap and permutation groups images by **identity cluster**. An identity cluster is a connected component of subject IDs that share byte-identical image files. The code covers:
- the integrity gate (duplicate detection, clusters);
- the transfer matrix;
- separability analyses and their null references;
- the guide-region analysis;
- intensity/resolution alignment;
- the synthetic-shift ladders;
- hand-crafted features, ViT-B/16, fine-tuning and DANN;
- the frozen LUPI arms;
- the Holm-corrected confirmatory tests (an additional analysis, not reported in the current manuscript);
- the restore stage: harmonisation of each axis, template robustness checks, EfficientNet-B0 replication, random-halves separability, the Grad-CAM border check and the transfer audit protocol output.

No data, images, feature caches or model weights are included. `results/` holds derived results only (JSON and CSV), including `clusters.csv`, which lists dataset file names, hashes, cluster IDs and labels. Its paths are from the original run, so run `gate.py` first: it rewrites `clusters.csv` relative to your `DATA_DIR`.

## Data sources

Download the archives yourself and extract them under one folder, `DATA_DIR`.

| Dataset | Download page / URL |
|---|---|
| HandPD spirals | https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/ (archive `Spiral_HandPD.zip`) |
| NewHandPD spirals (healthy, patients) | https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/ (archives `NewHealthy/HealthySpiral.zip` and `NewPatients/PatientSpiral.zip`). The metadata and signal files used only by the LUPI scripts (`NewSpiral.csv`, `HealthySignal.zip`, `PatientSignal.zip`) are distributed on the same page. |
| ParkD | Parkinson's Drawings dataset on Kaggle, https://www.kaggle.com/kmader/parkinsons-drawings. The reported run read a GitHub copy of that dataset, whose README names the Kaggle dataset as its source (archive SHA-256 below). |

SHA-256 of the archives used for the reported run:
- `Spiral_HandPD.zip`: d330ae3dbc1ac80ffa1e05b61f11253f6ea52cf50cbfbf27f5411a87f8e6d42b
- `HealthySpiral.zip`: ac7241e940ce26063980e24b74c961b7140d24f7cda924f39b49711733c80b50
- `PatientSpiral.zip`: 894f725fe1d558606bbe08c98d2bce412c9f8db55b9a1a902ce49c1f11534f1a
- ParkD mirror zip: aa0f4231e4fd179b6a829ee8799d0cedbd261f1cc67aea3109a5713fa8a53420

## Internal dataset names

The code and the JSON keys use these internal names for the data sets:

- `SP_clean`: the pooled, de-duplicated São Paulo set.
- `NH_ddp`: de-duplicated NewHandPD.
- `NH_new`: the NewHandPD images not in HandPD.
- `HandPD_unseen`: the HandPD images not in NewHandPD.

## Expected folder layout

```
DATA_DIR/
  HandPD/SpiralControl/*.jpg
  HandPD/SpiralPatients/*.jpg
  NH_healthy/HealthySpiral/*.jpg
  NH_patient/PatientSpiral/*.jpg
  ParkD_mirror/Parkinsons_image_classification-master/data/spiral/{training,testing}/{healthy,parkinson}/*.png
  ParkD_mirror/Parkinsons_image_classification-master/data/drawings/spiral/...   (byte-identical copy, used by the gate)
  identity_checks/NewSpiral.csv, HealthySignal.zip, PatientSignal.zip            (LUPI scripts only)
```

Outputs go to `results/` (or `OUT_DIR`), and feature caches to `cache/` (or `CACHE_DIR`).

## Environment

Python 3.11.

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Windows; .venv/bin/pip on Linux/macOS
```

Pillow is pinned on purpose: São Paulo JPEGs decode to slightly different pixels under other Pillow builds, which moves frozen features. Set the data path either way:

```
export DATA_DIR=/path/to/DATA_DIR        # or put {"data_dir": "/path/to/DATA_DIR"} in config.json
```

Run every command from `src/`.

## One command per table or figure

| Output | Command (from `src/`) | Writes |
|---|---|---|
| Integrity gate, identity clusters (run first) | `python gate.py` | `results/gate.json`, `results/clusters.csv` |
| Anchor values (reproduction check) | `python p0_reproduce.py` | `results/P0_reproduce.json` |
| Dataset characterisation; example masks | `python characterise.py` | `results/P1_characterisation.json`, `results/figures/S_examples.png` |
| Transfer matrix | `python transfer_matrix.py` | `results/P2_transfer.json` |
| Within-site and decomposition CIs (seed-pooled) | `python seed_pooled.py` | `results/P3_seedpooled.json` |
| Separability and null references | `python separability.py` | `results/P4_separability.json` |
| Guide-region arms (needs characterise.py) | `python guide_region.py` | `results/P5_guide_region.json` |
| Hand-crafted features | `python handcrafted.py` | `results/P6_handcrafted.json` |
| ViT-B/16 | `python vit.py` | `results/P7a_vit.json` |
| Fine-tuned ResNet-18 (GPU recommended) | `python finetune.py` | `results/P7b_finetune.json` |
| DANN vs source-only MLP | `python dann.py` | `results/P7c_dann.json` |
| Intensity / resolution alignment | `python align_test.py` | `results/align.json` |
| Synthetic-shift ladders (H1–H5) | `python synthetic_shift.py` | `results/task1/01_dose_response.json` |
| H1 reanalysis (needs synthetic_shift.py) | `python synthetic_shift_h1.py` | `results/P8_h1_reanalysis.json` |
| Holm-corrected T1–T6 | `python holm.py` | `results/P9_holm.json` |
| LUPI frozen arms (pairing audit, then E1/E2) | `python lupi_pairing_audit.py` then `python lupi_frozen.py` | `results/step_E0.json`, `results/step_E12.json` |
| LUPI fine-tuned arms (needs the two results above; GPU recommended) | `python step_E3.py` | `results/step_E3.json` |
| Guide-region signal source: geometry probe, registered occlusion, combined models (needs seed_pooled.py) | `python guide_source.py` | `results/Q2_guide_source.json` |
| Post hoc feature subsets of the geometry probe, not pre-registered (needs guide_source.py) | `python guide_posthoc_subsets.py` | `results/Q2_posthoc_subsets.json` |
| ParkD faint-stroke sensitivity of T5 (needs guide_region.py) | `python faint_strokes.py` | `results/Q3_faint_strokes.json` |
| Working figures from an earlier numbering, not the submitted figures (needs the scripts above; Fig2 here shows dataset images and is not for republication) | `python figures.py` | `results/figures/paper/*.tif`, `*.png`, `results/FIGURE_SOURCES.md` |
| Canonical paper numbers of the earlier draft, one value per quantity (run last) | `python paper_numbers.py` | `results/paper_numbers.json`, `results/PAPER_NUMBERS.md`, `results/Q1_derived.json` |

### Restore stage (`src/restore/`, added in v1.1.0)

These scripts share `restore/rc.py`, which reads `results/clusters.csv` (so run `gate.py` first) and takes `DATA_DIR`, `OUT_DIR` and `CACHE_DIR` from `config.py`. They write to `results/restore/` (`OUT_DIR/restore`) and cache features in `cache/restore/`.

| Output | Command (from `src/`) | Writes |
|---|---|---|
| Restore-stage integrity gate: rebuilds the clusters and checks them row for row against `results/clusters.csv` | `python restore/gate_restore.py [TAG]` | `results/restore/gate_<TAG>.json`, `results/restore/clusters.csv` |
| Step A: fingerprint decomposition. A1 separability after harmonising each axis, A2 transfer after harmonising each axis (harmonisation table), A3 single-axis summaries | `python restore/step_A.py` | `results/restore/step_A.json` |
| Step B: template robustness. B1 surviving-guide fraction, B2 threshold sweep (t = 8 to 25), B3 residual ink, B4 bounding-box drawing, B5 hand-crafted features | `python restore/step_B.py` | `results/restore/step_B.json` |
| Step B3 follow-up by residual-ink third (exploratory, not pre-registered) | `python restore/step_B3_explore.py` | `results/restore/step_B3_exploratory.json` |
| Step C: EfficientNet-B0 replication beside ResNet-18; Step D: random-halves separability (20 splits per dataset) | `python restore/step_CD.py` | `results/restore/step_C.json`, `results/restore/step_D.json` |
| Step G: fine-tuned template-only ResNet-18 and the Grad-CAM border check (GPU recommended; uses `ft.py`) | `python restore/step_G.py` | `results/restore/step_G.json`, `results/restore/step_G_maps_seed0.npz` (not committed), `results/figures/G_overlay_*.png` |
| Transfer audit protocol output on the de-duplicated sets, with the two negative controls (needs `results/task1/01_dose_response.json`) | `python restore/audit_clean_conv.py` | `results/restore/audit_clean.json` |
| Clean rebuild (converged): within-site, transfer, decomposition, single-split separability with intervals, ParkD with its largest codes removed (added in v1.1.1) | `python restore/rebuild_conv.py` | `results/restore/rebuild.json` |

## Current manuscript → script → output

This table maps the manuscript as submitted to PLOS ONE (version 2) to the code. Result files are in `results/`. Values are given to three decimals, as in the manuscript.

| Manuscript item | Content | Script | Output (keys) |
|---|---|---|---|
| Table 1 | Representative spiral-image studies | none (literature table) | – |
| Table 2 | Overview of the three datasets | `gate.py`, `characterise.py` | `gate_final.json` (`per_dataset`, `checks`; `gate.py` writes it as `gate.json`), `clusters.csv`, `P1_characterisation.json` |
| Table 3 | Experimental setup | none (settings, as coded in `common.py` and `restore/rc.py`) | – |
| Table 4 | Transfer matrix | `transfer_matrix.py` (off-diagonal), `seed_pooled.py` (diagonal) | `P2_transfer.json` (`cells/<direction>/point`, `CI`), `P3_seedpooled.json` (`within/<set>/mean_bacc`) |
| Table 5 | Source-classifier separability and transfer outcome | `restore/rebuild_conv.py` (the four pair rows); `restore/step_CD.py` (random halves) | `restore/rebuild.json` (`separability/clean/{SP_clean_vs_ParkD, SP_clean_HC_vs_ParkD_HC, HandPD_vs_NH_new, HandPD_HC_vs_NH_new_HC}`: `grouped_seed42_balanced_mean_of_folds`, `grouped_pooled_oof_CI`); `restore/step_D.json` (`datasets/<set>/mean`, `min`, `max`). See the note on Table 5 below. |
| Table 6 | Baseline transfer and the change from harmonising colour, resolution, intensity and the guide on both sides | `restore/step_A.py` | `restore/step_A.json` (`A2/<direction>/raw/point/bacc`; `A2/<direction>/<axis>/delta_bacc_vs_raw/point`, `CI`) |
| Table 7 | Decomposition within São Paulo, ResNet-18 and EfficientNet-B0 | `restore/step_CD.py`, `restore/step_B.py` | `restore/step_C.json` (`<backbone>/template/{rgb,templ,draw,draw_bbox}`, `<backbone>/paired`); `restore/step_B.json` (`B5/handcrafted`) |
| Table 8 | Privileged-information transfer, NewHandPD → ParkD | `lupi_frozen.py`, `step_E3.py` | `step_E12.json` (`E2/baseline`, `E2/variants`, `E2/CORAL`), `step_E3.json` (`arms`, `effects`) |
| Table 9 | Backbone replication (frozen features) | `restore/step_CD.py` | `restore/step_C.json` (`resnet18/...`, `effb0/...`: `within`, `transfer`, `separability`, `template`, `paired/inplace-bbox`) |
| Table 10 | Synthetic shift at full severity, seed 0 | `synthetic_shift.py` | `task1/01_dose_response.json` (`points/<ladder>[a = 1]`: `sep_bacc`, `seed0`, `seed0_ci95`) |
| Table 11 | Audit output on the real pairs and the two negative controls | `restore/audit_clean_conv.py` | `restore/audit_clean.json` (`pairs/<pair>`, `negative_controls_from_task1`) |
| Fig 1 | Overall pipeline (block diagram) | none: drawn by hand | – |
| Fig 2 | Colour decomposition of a São Paulo spiral (original, drawing only, template only) | masks from `render()` in `common.py` / `restore/rc.py` (`draw`: dark and b > 25; `templ`: dark and abs(b) ≤ 15) | The plotting script is not in this repository. The figure shows a dataset image, which is not distributed. |
| Fig 3 | Transfer audit protocol (block diagram) | none: drawn by hand | – |
| Fig 4 | Clinical metrics within São Paulo and under transfer to ParkD | `seed_pooled.py`, `transfer_matrix.py` | `P3_seedpooled.json` (`within/SP_clean/seed0_oof`: sens, spec, auc, ece); `P2_transfer.json` (`cells/SP_clean->ParkD/point`). The plotting script is not in this repository. |
| Fig 5 | Synthetic acquisition shift: (a) accuracy against severity, (b) accuracy against separability | `synthetic_shift.py` | `task1/01_dose_response.json` (`points/<ladder>[k]`: `a`, `sep_bacc`, `seed0/bacc`). The plotting script is not in this repository. |

### Numbers in the text

| Manuscript statement | Script | Output (keys) |
|---|---|---|
| Within-site accuracy (HandPD 0.862, NewHandPD 0.864, ParkD 0.814, São Paulo 0.910 [0.865, 0.945]) | `seed_pooled.py` (also `restore/step_CD.py`) | `P3_seedpooled.json` (`within/<set>`); `restore/step_C.json` (`resnet18/within`) |
| Sensitivity, specificity, AUROC and ECE within São Paulo and under transfer | `seed_pooled.py`, `transfer_matrix.py` | as Fig 4 |
| ParkD with its two largest codes removed (0.657 to 0.779 within, 0.621 to 0.647 transfer) | `restore/rebuild_conv.py` | `restore/rebuild.json` (`parkd/{noV55HE,noV03PE,noBoth}/within/bacc_mean_of_folds_mean_seeds`, `parkd/<tag>/SP_clean->ParkD/point/bacc`) |
| Harmonising colour, resolution and intensity together (0.999), and the guide as well (0.998); single-axis summaries (0.990 or above) | `restore/step_A.py` | `restore/step_A.json` (`A1/SP_clean_vs_ParkD/<chain>/mean`, `A3/SP_clean_vs_ParkD/<axis>/mean`) |
| One-sided brightness and contrast alignment (−0.157 and −0.127; reverse direction 0.486 to 0.535) | `align_test.py` | `align.json` (`primary`, `directions`) |
| Template only 0.836, drawing only 0.828, paired differences | `restore/step_CD.py` | `restore/step_C.json` (`resnet18/template`, `resnet18/paired`) |
| Surviving-guide fraction alone (AUROC 0.707, balanced accuracy 0.678; higher in patients at every threshold) | `restore/step_B.py` | `restore/step_B.json` (`B1`) |
| Template-only accuracy from threshold 8 to 25 (0.830 to 0.856) | `restore/step_B.py` | `restore/step_B.json` (`B2/per_t/<t>/mean_bacc`) |
| Residual ink in the template-only image (Limitations) | `restore/step_B.py`, `restore/step_B3_explore.py` | `restore/step_B.json` (`B3`), `restore/step_B3_exploratory.json` |
| Grad-CAM border check (interior 0.336 against border 0.251; guide hotter than background in 18% of images) | `restore/step_G.py` | `restore/step_G.json` (`guard`) |
| Ten guide measurements (0.788 within São Paulo, 0.811 within HandPD; +0.002 when added to the network features) | `guide_source.py` | `Q2_guide_source.json` (`a_geometry`, `a2_geometry_within_HandPD_only`, `c_combined`) |
| Image width and height alone (0.776), guide density alone (0.710) | `guide_posthoc_subsets.py` | `Q2_posthoc_subsets.json` (`subsets`) |
| Guide alignment by cross-correlation did not reach its pre-set line | `guide_source.py` | `Q2_guide_source.json` (`b_registered_occlusion`) |
| Bounding-box normalised drawing (−0.027) and hand-crafted features (0.816; network ahead by 0.089) | `restore/step_B.py` | `restore/step_B.json` (`B4`, `B5`) |
| Drawing-only São Paulo → binarised ParkD (0.637 against 0.549; difference 0.088) | `guide_region.py` | `P5_guide_region.json` (`arms/A3`, `arms/A2`, `paired/A3-A2`) |
| Kinematic lane (0.792) and fusion (0.915) on 57 NewHandPD identifiers | `lupi_frozen.py` | `step_E12.json` (`E1`) |
| H1 ρ = −0.818 [−0.932, −0.668], refit bootstrap | `synthetic_shift_h1.py` | `P8_h1_reanalysis.json` (`pooled_rho_42_point_estimate`, `c2_refit_bootstrap`) |
| H2 and H3, within-ladder correlations, AUROC at full severity | `synthetic_shift.py`, `synthetic_shift_h1.py` | `task1/01_dose_response.json` (`hypotheses`, `points`), `P8_h1_reanalysis.json` (`a_within_ladder`) |

**Note on Table 5.** The four pair rows, with their 95% intervals, come from `restore/rebuild.json` (single cluster-grouped split, seed 42, as the audit protocol uses; `restore/audit_clean.json` gives the same point values). The random-halves row comes from `restore/step_D.json`. `restore/step_C.json` gives the five-seed values for the same pairs (0.843 and 0.796).

## Additional analyses (in the repository, not in the manuscript)

These were run for the project and are kept for completeness. The current manuscript does not report them.

| Analysis | Script | Output |
|---|---|---|
| ViT-B/16 frozen features | `vit.py` | `P7a_vit.json` |
| Fine-tuned ResNet-18, São Paulo ↔ ParkD (FT-base, FT-aug) | `finetune.py` | `P7b_finetune.json` |
| DANN and source-only MLP; rerun and comparison | `dann.py` | `P7c_dann.json`, `Q7_dann_rerun.json`, `Q7_feature_diff.json`, `Q7_release_compare.json` |
| LUPI frozen pairing audit | `lupi_pairing_audit.py` | `step_E0.json` (redacted, see Notes) |
| Separability with colour and guide removed, and its null references | `separability.py` | `P4_separability.json` |
| Holm-corrected T1–T6 | `holm.py` | `P9_holm.json` |
| ParkD faint-stroke sensitivity | `faint_strokes.py` | `Q3_faint_strokes.json` |
| Figures and supporting tables of the earlier draft (v1.0.0) | `paper/fig2_schematic.py`, `paper/fig3_scores.py`, `paper/figs_paper.py`, `paper/supporting_tables.py`, `figures.py`, `paper_numbers.py` | `supporting_run10/S1_Table.csv` to `S7_Table.csv`, `Q1_derived.json`, `Q5_figure_checks.json` |

Commands for the `paper/` scripts (earlier draft), from `src/`:

```
python paper/fig2_schematic.py ../figures_paper
python paper/fig3_scores.py ../results ../cache/resnet18_rgb.npz ../figures_paper
python paper/figs_paper.py ../results ../figures_paper
python paper/supporting_tables.py ../results/supporting_run10 ../results ../results/align.json ../results/task1/01_dose_response.json ../supporting
```

`fig3_scores.py` needs `cache/resnet18_rgb.npz`, which any script that computes ResNet-18 features on the full images writes (for example `p0_reproduce.py`). Features are not distributed.

## Notes

- **`results/step_E0.json` is redacted.** The person ID, age and gender fields read from the signal file headers were removed, and person ID keys were replaced by neutral labels. It therefore differs from what `lupi_pairing_audit.py` writes when run with the data. The pairing decisions and counts are unchanged, and `lupi_frozen.py` and `step_E3.py` do not read the removed fields.
- **`step_E3.py`** was added for this release with its import line, docstring and spec string changed, and was not rerun afterwards. `results/step_E3.json` comes from the original run, so its `spec` field keeps the original wording.
- **Classifier, everywhere:** StandardScaler + LogisticRegression(C = 1, lbfgs, tol = 1e-8, max_iter = 100000, class_weight = "balanced"), threshold 0.5. Every JSON records its ConvergenceWarning count, which should be 0.
- **CIs:** 95% cluster bootstrap with 2000 draws (clusters resampled within class, seed 0). Differences use a paired cluster bootstrap on identical test rows.
- **Cluster IDs** in `clusters.csv` are renumbered when the set of input files differs from the original run. Only their sort order matters, and it is unchanged.
- **The ResNet-18, EfficientNet-B0 and ViT-B/16 ImageNet weights** are downloaded by torchvision on first use.
- **Reproduction check for v1.1.0.** `restore/step_CD.py` (Step D only) and `restore/step_A.py` were rerun from this release on CPU (torch 2.5.1+cpu, the pinned requirements), with fresh feature caches, and compared with `results/restore/` at three decimals. Step D: 111 of 112 values agree; every mean, minimum and maximum agrees, and one per-split value (SP_clean, split 16) is 0.535 against 0.537. Step A: all A1 (harmonised separability, including 0.999 and 0.998) and A3 values agree; in A2, 23 of the 24 harmonisation-table cells and all six baselines agree, with the same cells excluding zero. The exception is HandPD → ParkD with intensity matching, −0.039 [−0.098, 0.000] on rerun against −0.029 [−0.084, 0.000] in `step_A.json` and Table 6, not significant in either; the difference is one ParkD patient image crossing the 0.5 threshold. The remaining A2 differences are below 0.002 (AUROC, ECE and interval ends). The original run read GPU-computed ResNet-18 features, which differ slightly from CPU-computed ones.
- **`restore/rebuild_conv.py`** (added in v1.1.1) was copied with its paths changed to `config.py` and one further change: the original stopped unless every feature was already in its cache, while the release copy computes missing features and saves them to `cache/restore/`. It was not rerun for this release; `results/restore/rebuild.json` is the original output, unchanged. On a rerun its built-in sanity check compares three transfer values with fixed expected values and stops if they differ at three decimals.
- **Restore-stage scripts** (`src/restore/`) were copied from the original analysis with only their paths changed (to `config.py`) and their docstrings updated. `audit_clean_conv.py` also skips pairs whose data set has no images: Istanbul, which this release does not distribute or render, so a rerun writes the four São Paulo / ParkD pairs and the two negative controls, not the two Istanbul rows of `results/restore/audit_clean.json`. `gate_restore.py` runs its comparison with the earlier cluster definition only if `00b_crossdup.json` is present in `DATA_DIR`. The `spec` strings in these scripts and their JSON name a pre-registration file (`PREREG.md`) that is not distributed. `results/restore/*.json` come from the original run and are unchanged.
