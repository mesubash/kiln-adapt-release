"""False positives on kiln-free vs kiln tiles, per arm (paper analysis). Usage: python scripts/fp_analysis.py
Reads saved test evaluations (eval_<arm>_dkT.npz); score threshold 0.25 = the detector's default operating point."""
import os
import numpy as np
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = {"Dhaka": ["work", "work_s1", "work_s2"], "Punjab": ["work_pb_s0", "work_pb_s1", "work_pb_s2"],
        "Chittagong": ["work_ctg_s0", "work_ctg_s1", "work_ctg_s2"]}
TH = 0.25
for reg, ws in RUNS.items():
    for arm in ("source", "control_sc", "fix_sc"):
        fp_empty, fp_kiln, tp, ngt = [], [], [], []
        for w in ws:
            tiles, det_tile, score, is_tp, gt_per_tile = np.load(f"{K}/{w}/eval_{arm}_dkT.npz", allow_pickle=True)["res"].item()["all"]
            keep = score >= TH
            empty = gt_per_tile[det_tile] == 0
            fp_empty.append(int((keep & empty & (is_tp == 0)).sum()))
            fp_kiln.append(int((keep & ~empty & (is_tp == 0)).sum()))
            tp.append(int((keep & (is_tp == 1)).sum()))
            ngt.append(int(gt_per_tile.sum()))
        n_empty = int((gt_per_tile == 0).sum())
        print(f"{reg:10s} {arm:10s} empty tiles {n_empty:4d}/{len(tiles):4d}  FP on empty {np.mean(fp_empty):6.1f}  "
              f"FP on kiln tiles {np.mean(fp_kiln):6.1f}  recall {np.mean(tp) / np.mean(ngt):.2f}  (mean of 3 seeds)")
