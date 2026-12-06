"""Seed ensemble of fix_sc models from given work dirs (rules.md final configuration). Usage: ensemble_dirs.py <data_dir> <out_json> <work_dir>...
Union of detections (conf 0.05), rotated NMS IoU 0.5, score = max; reports single-seed and ensemble CA mAP50 on T."""
import json, os, sys
import numpy as np
data, out, works = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.argv = [sys.argv[0], data, works[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402
d = f"{data}/dk_T"
preds = [P.predict(YOLO(f"{w}/runs/fix_sc/weights/best.pt"), d, conf=0.05) for w in works]
single = [P.ap(*[P.match(p, d)[i] for i in (1, 3, 4)]) for p in preds]
ens = {}
for t in preds[0]:
    keep = []
    for c, s, q in sorted([b for p in preds for b in p.get(t, [])], key=lambda b: -b[1]):
        if all(P.iou(q, k[2]) < 0.5 for k in keep):
            keep.append((c, s, q))
    ens[t] = keep[:300]
r = P.match(ens, d)
np.savez(out.replace(".json", "_ens_dkT.npz"), res=np.array({"all": r}, dtype=object))
res = {"single": [round(x, 2) for x in single], "single_mean": round(float(np.mean(single)), 2), "ensemble": round(P.ap(r[1], r[3], r[4]), 2)}
json.dump(res, open(out, "w")); print("ENSEMBLE", res, flush=True)
