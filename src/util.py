"""Small helpers for the PLOS run (kept out of pc.py so pc.py stays a near-verbatim copy of rc.py)."""
import os, json, time, datetime
from config import OUT_DIR
TF = os.path.join(OUT_DIR, "timing.json")
def timing(step, seconds, **extra):
    d = json.load(open(TF)) if os.path.exists(TF) else {}
    d[step] = {"seconds": round(float(seconds), 1), "finished": datetime.datetime.now().isoformat(timespec="seconds"), **extra}
    json.dump(d, open(TF, "w"), indent=1)
class Timer:
    def __init__(self, step): self.step = step
    def __enter__(self): self.t = time.time(); return self
    def __exit__(self, *a): timing(self.step, time.time() - self.t, status="ok" if a[0] is None else f"error: {a[0].__name__}")
