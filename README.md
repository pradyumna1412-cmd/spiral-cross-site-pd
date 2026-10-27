# Cross-site transfer of spiral-drawing Parkinson's screening: analysis code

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

No data, images, feature caches or model weights are included.

## Data sources

Download the archives yourself and extract them under one folder, `DATA_DIR`.

| Dataset | Download page / URL |
|---|---|
| HandPD spirals | https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/ (archive `Spiral_HandPD.zip`) |
| NewHandPD spirals (healthy, patients) | same page: `NewHealthy/HealthySpiral.zip` and `NewPatients/PatientSpiral.zip` under https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/ |
| NewHandPD metadata and signals (`NewSpiral.csv`, `HealthySignal.zip`, `PatientSignal.zip`; only for the LUPI scripts) | URL: to be filled by authors |
| ParkD (spiral drawings; GitHub mirror used here) | https://codeload.github.com/gina-santana/Parkinsons_image_classification/zip/refs/heads/master |

SHA-256 of the archives used for the reported run:
- `Spiral_HandPD.zip`: d330ae3dbc1ac80ffa1e05b61f11253f6ea52cf50cbfbf27f5411a87f8e6d42b
- `HealthySpiral.zip`: ac7241e940ce26063980e24b74c961b7140d24f7cda924f39b49711733c80b50
- `PatientSpiral.zip`: 894f725fe1d558606bbe08c98d2bce412c9f8db55b9a1a902ce49c1f11534f1a
- ParkD mirror zip: aa0f4231e4fd179b6a829ee8799d0cedbd261f1cc67aea3109a5713fa8a53420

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
| Table 1, dataset characterisation; Fig. S examples | `python characterise.py` | `results/P1_characterisation.json`, `results/figures/S_examples.png` |
| Table 2, transfer matrix | `python transfer_matrix.py` | `results/P2_transfer.json` |
| Within-site and decomposition CIs (seed-pooled) | `python seed_pooled.py` | `results/P3_seedpooled.json` |
| Separability and null references | `python separability.py` | `results/P4_separability.json` |
| Table 3, guide-region arms (needs characterise.py) | `python guide_region.py` | `results/P5_guide_region.json` |
| Hand-crafted features | `python handcrafted.py` | `results/P6_handcrafted.json` |
| ViT-B/16 | `python vit.py` | `results/P7a_vit.json` |
| Fine-tuned ResNet-18 (GPU recommended) | `python finetune.py` | `results/P7b_finetune.json` |
| DANN vs source-only MLP | `python dann.py` | `results/P7c_dann.json` |
| Table 4, model breadth | the five commands above | |
| Intensity / resolution alignment | `python align_test.py` | `results/align.json` |
| Synthetic-shift ladders (H1–H5) | `python synthetic_shift.py` | `results/task1/01_dose_response.json` |
| H1 reanalysis (needs synthetic_shift.py) | `python synthetic_shift_h1.py` | `results/P8_h1_reanalysis.json` |
| Table 5, Holm-corrected T1–T6 | `python holm.py` | `results/P9_holm.json` |
| LUPI frozen arms (pairing audit, then E1/E2) | `python lupi_pairing_audit.py` then `python lupi_frozen.py` | `results/step_E0.json`, `results/step_E12.json` |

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

## Notes

- **Classifier, everywhere:** StandardScaler + LogisticRegression(C = 1, lbfgs, tol = 1e-8, max_iter = 100000, class_weight = "balanced"), threshold 0.5. Every JSON records its ConvergenceWarning count, which should be 0.
- **CIs:** 95% cluster bootstrap with 2000 draws (clusters resampled within class, seed 0). Differences use a paired cluster bootstrap on identical test rows.
- **Cluster IDs** in `clusters.csv` are renumbered when the set of input files differs from the original run. Only their sort order matters, and it is unchanged.
- **The ResNet-18 and ViT-B/16 ImageNet weights** are downloaded by torchvision on first use.
