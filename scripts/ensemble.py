"""Seed ensemble at inference (rules.md I3): union of the three seeds' fix_sc detections, rotated NMS IoU 0.5, score = max.
Usage: python scripts/ensemble.py <region>   (CPU)"""
import os, sys
import numpy as np
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG = {"Dhaka": ("yolo", ["work", "work_s1", "work_s2"]), "Punjab": ("yolo_pb", ["work_pb_s0", "work_pb_s1", "work_pb_s2"]),
       "Chittagong": ("yolo_ctg", ["work_ctg_s0", "work_ctg_s1", "work_ctg_s2"])}
data, runs = REG[sys.argv[1]]
sys.path.insert(0, f"{K}/scripts")
sys.argv = [sys.argv[0], f"{K}/data/{data}", "/tmp"]
import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402
P.DEV = "cpu"
d = f"{K}/data/{data}/dk_T"
preds = [P.predict(YOLO(f"{K}/{w}/runs/fix_sc/weights/best.pt"), d, conf=0.05) for w in runs]
singles = [P.ap(*[P.match(p, d)[i] for i in (1, 3, 4)]) for p in preds]
ens = {}
for t in preds[0]:
    boxes = sorted([b for p in preds for b in p.get(t, [])], key=lambda b: -b[1])
    keep = []
    for c, s, q in boxes:
        if all(P.iou(q, k[2]) < 0.5 for k in keep):
            keep.append((c, s, q))
    ens[t] = keep[:300]
e = P.ap(*[P.match(ens, d)[i] for i in (1, 3, 4)])
print(f"{sys.argv[0]} singles {[round(x, 2) for x in singles]} mean {np.mean(singles):.2f} | ensemble {e:.2f} ({e - np.mean(singles):+.2f})", flush=True)
