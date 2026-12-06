"""Table of CA mAP50 on T for every arm in every nano run (reads saved evaluations). Usage: python scripts/collect_arms.py"""
import os, sys
import numpy as np
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{K}/scripts"); sys.argv = [sys.argv[0], f"{K}/data/yolo", "/tmp"]
import pipeline as P  # noqa: E402
RUNS = ["work", "work_s1", "work_s2", "work_pb_s0", "work_pb_s1", "work_pb_s2", "work_ctg_s0", "work_ctg_s1", "work_ctg_s2"]
ARMS = ["source", "fix_sc", "abl_noshape", "abl_noneg", "abl_plain", "fix_sc_r2", "tent"]
print("run".ljust(12) + "".join(a[:11].rjust(12) for a in ARMS))
for w in RUNS:
    row = []
    for a in ARMS:
        f = f"{K}/{w}/eval_{a}_dkT.npz"
        if os.path.exists(f):
            t, dt, ds, dtp, ngt = np.load(f, allow_pickle=True)["res"].item()["all"]; row.append(f"{P.ap(dt, dtp, ngt):.2f}")
        else:
            row.append("-")
    print(w.ljust(12) + "".join(x.rjust(12) for x in row))
