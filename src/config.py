"""Paths. DATA_DIR (environment variable, or "data_dir" in ../config.json) must contain:
  HandPD/SpiralControl, HandPD/SpiralPatients, NH_healthy/HealthySpiral, NH_patient/PatientSpiral,
  ParkD_mirror/Parkinsons_image_classification-master/data/spiral/...,
  identity_checks/ (NewSpiral.csv, HealthySignal.zip, PatientSignal.zip; only for lupi_frozen.py)
Outputs go to OUT_DIR (env, default ../results); feature caches to CACHE_DIR (env, default ../cache)."""
import os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_cfg = json.load(open(os.path.join(ROOT, "config.json"))) if os.path.exists(os.path.join(ROOT, "config.json")) else {}
DATA_DIR = os.environ.get("DATA_DIR") or _cfg.get("data_dir")
if not DATA_DIR: raise SystemExit("Set DATA_DIR (environment variable) or data_dir in config.json")
OUT_DIR = os.environ.get("OUT_DIR") or os.path.join(ROOT, "results")
CACHE_DIR = os.environ.get("CACHE_DIR") or os.path.join(ROOT, "cache")
FIG_DIR = os.path.join(OUT_DIR, "figures")
for d in (OUT_DIR, CACHE_DIR, FIG_DIR): os.makedirs(d, exist_ok=True)
