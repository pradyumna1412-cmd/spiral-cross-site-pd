# Cross-site transfer of spiral-drawing Parkinson's screening: analysis code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23946104.svg)](https://doi.org/10.5281/zenodo.23946104)

Archived on Zenodo. Concept DOI (all versions): [10.5281/zenodo.23946104](https://doi.org/10.5281/zenodo.23946104). Version DOI for v1.0.0: [10.5281/zenodo.23946106](https://doi.org/10.5281/zenodo.23946106).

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
- the Holm-corrected confirmatory tests.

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

## Names used in the paper

The code and the JSON keys use internal names. The paper uses these:

| Code | Paper |
|---|---|
| `SP_clean` | SP (pooled São Paulo, de-duplicated) |
| `NH_ddp` | NH |
| `NH_new` | NH-unique |
| `HandPD_unseen` | HandPD-unseen |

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
| Canonical paper numbers, one value per quantity (run last) | `python paper_numbers.py` | `results/paper_numbers.json`, `results/PAPER_NUMBERS.md`, `results/Q1_derived.json` |

## Paper numbers → script → output

| Paper number | Script | JSON (key) |
|---|---|---|
| SP_clean → ParkD balanced accuracy, AUROC, sensitivity, specificity, ECE | `transfer_matrix.py` | `P2_transfer.json` (`cells/SP_clean->ParkD/point`) |
| Every other transfer cell | `transfer_matrix.py` | `P2_transfer.json` (`cells/<cell>/point`, `CI`, `permutation`) |
| ParkD → NewHandPD old ID-grouped value | `transfer_matrix.py` | `P2_transfer.json` (`ParkD_NH_recheck`) |
| Within-site balanced accuracy (HandPD, NH_ddp, ParkD, SP_clean) | `seed_pooled.py` | `P3_seedpooled.json` (`within/<set>/mean_bacc`, `seed_pooled_CI`) |
| Full / drawing-only / template-only and paired differences | `seed_pooled.py` | `P3_seedpooled.json` (`decomposition`) |
| Separability SP_clean vs ParkD (colour and guide removed); null references | `separability.py` | `P4_separability.json` |
| Guide-region arms A0–A4, R3; A3 − A2 | `guide_region.py` | `P5_guide_region.json` (`arms`, `paired`) |
| Hand-crafted transfer | `handcrafted.py` | `P6_handcrafted.json` |
| ViT-B/16 | `vit.py` | `P7a_vit.json` |
| Fine-tuned FT-base / FT-aug | `finetune.py` | `P7b_finetune.json` |
| DANN, source-only MLP | `dann.py` | `P7c_dann.json` |
| Alignment arms (C-intensity primary test) | `align_test.py` | `align.json` (`primary`, `directions`) |
| Synthetic-shift H1 ρ and ladders | `synthetic_shift.py`, `synthetic_shift_h1.py` | `task1/01_dose_response.json` (`hypotheses`), `P8_h1_reanalysis.json` |
| T1–T6 raw and Holm-adjusted p | `holm.py` | `P9_holm.json` (`tests`) |
| LUPI frozen privilege effects | `lupi_frozen.py` | `step_E12.json` |

## Paper tables and figures → script → output

Result files are in `results/`. Commands for the `paper/` scripts are below the table.

| Paper item | Script | Output or source JSON |
|---|---|---|
| Table 1 | `characterise.py` | `P1_characterisation.json` |
| Table 2 | `transfer_matrix.py` | `P2_transfer.json` |
| Table 3 | `align_test.py` | `align.json` |
| Table 4 | `guide_region.py`, `guide_source.py`, `guide_posthoc_subsets.py` | `P5_guide_region.json`, `Q2_guide_source.json`, `Q2_posthoc_subsets.json` |
| Table 5 | `holm.py` | `P9_holm.json` |
| Fig 2 | `paper/fig2_schematic.py` | `Fig2.tif`, `Fig2.png` (synthetic schematic, no dataset images) |
| Fig 3 | `paper/fig3_scores.py` | `Fig3.tif`, `Fig3.png` (from `P2_transfer.json`, `clusters.csv` and the ResNet-18 feature cache) |
| Figs 4–6 and S1 Fig | `paper/figs_paper.py` | `Fig4`, `Fig5`, `Fig6`, `S1_Fig` (`.tif`, `.png`) (from `P2_transfer.json`, `P3_seedpooled.json`, `P4_separability.json`, `P5_guide_region.json`, `P6_handcrafted.json`, `P7a_vit.json`, `P7b_finetune.json`, `P8_h1_reanalysis.json`) |
| S1–S7 Table | `paper/supporting_tables.py` | `S1_Table.csv` to `S7_Table.csv`, `Supporting_Tables_S1-S7.xlsx` (from `supporting_run10/`, `align.json`, `task1/01_dose_response.json`, `Q7_dann_rerun.json`) |
| S1 Appendix | `lupi_pairing_audit.py`, `lupi_frozen.py`, `step_E3.py` | `step_E0.json` (redacted, see Notes), `step_E12.json`, `step_E3.json` |

From `src/`:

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
- **The ResNet-18 and ViT-B/16 ImageNet weights** are downloaded by torchvision on first use.
