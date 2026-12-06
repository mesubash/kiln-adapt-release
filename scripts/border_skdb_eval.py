"""Models on SKDB border-strip tiles (rules.md follow-up). CPU. Usage: python scripts/border_skdb_eval.py"""
import os, sys
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{K}/scripts")
sys.argv = [sys.argv[0], f"{K}/data/skdb_border", "/tmp"]
os.environ["KILN_DEVICE"] = "cpu"
import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402
P.DEV = "cpu"
d = f"{K}/data/skdb_border/dk_T"
for name, w in [("Nepal-adapted", "work_nepal/runs/fix_sc_nepal/weights/best.pt"), ("Dhaka source s0", "work/runs/source/weights/best.pt"),
                ("Dhaka fix_sc s0", "work/runs/fix_sc/weights/best.pt")]:
    preds = P.predict(YOLO(f"{K}/{w}"), d, conf=0.05)
    t, dt, ds, dtp, ngt = P.match(preds, d)
    keep = ds >= 0.25
    print(f"{name:16s} CA mAP50 {P.ap(dt, dtp, ngt):5.1f}  recall@0.25 {dtp[keep].sum() / ngt.sum():.2f}  "
          f"precision@0.25 {dtp[keep].sum() / max(keep.sum(), 1):.2f}  (kilns {int(ngt.sum())}, tiles {len(t)})", flush=True)
