"""C3 (rules.md "Competitor C3"): grid-cell paired bootstrap of ours_hbb - best(confmix, confmix_im) and ours_hbb - source,
from the saved Kaggle evaluations (run 1: source/control/ours; run 2: ConfMix arms). Usage: python -I scripts/c3_bootstrap.py"""
import os, sys
import numpy as np
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{K}/scripts")
sys.argv = [sys.argv[0], f"{K}/data/yolo", f"{K}/work"]
import pipeline as P  # noqa: E402

R1, R2 = f"{K}/kaggle/out_confmix", f"{K}/kaggle/out_confmix_r2"
load = lambda d, a: np.load(f"{d}/eval_{a}_dkT.npz", allow_pickle=True)["res"].item()["all"]
ap = lambda e, wt=None: P.ap(e[1], e[3], e[4], wt)
rng = np.random.default_rng(0)
for r in ("dk", "pb", "ctg"):
    ev = {a: load(f"{R1}/c3_{r}_s0", a) for a in ("source", "control_sc_hbb", "ours_hbb")}
    ev.update({a: load(f"{R2}/c3_{r}_s0", a) for a in ("confmix", "confmix_im")})
    tiles = ev["source"][0]
    assert all(list(e[0]) == list(tiles) for e in ev.values())
    best = max(("confmix", "confmix_im"), key=lambda a: ap(ev[a]))
    cell = np.array([f"{int(np.floor(float(t.split('_')[0]) * 10))}_{int(np.floor(float(t.split('_')[1]) * 10))}" for t in tiles])
    _, idx = np.unique(cell, return_inverse=True)
    n = idx.max() + 1
    out = [f"{a} {ap(e):.2f}" for a, e in ev.items()]
    for x, y in (("ours_hbb", best), ("ours_hbb", "source"), (best, "source")):
        ds = []
        for _ in range(2000):
            wt = np.bincount(rng.integers(0, n, n), minlength=n)[idx].astype(float)
            ds.append(ap(ev[x], wt) - ap(ev[y], wt))
        lo, hi = np.percentile(ds, [2.5, 97.5])
        out.append(f"{x}-{y} {ap(ev[x]) - ap(ev[y]):+.2f} [{lo:.2f}, {hi:.2f}]")
    print(r, f"cells {n}", " | ".join(out), flush=True)

# rules.md "C3 run 3": ours_hbb - confmix (15 epochs) per seed 0-2 (seed 0 from runs 1+2, seeds 1-2 from run 3)
R3 = f"{K}/kaggle/out_confmix_r3"
for r in ("dk", "pb", "ctg"):
    for sd in (0, 1, 2):
        dirs = {a: f"{R1}/c3_{r}_s0" for a in ("source", "control_sc_hbb", "ours_hbb")} | {"confmix": f"{R2}/c3_{r}_s0"} if sd == 0 \
            else {a: f"{R3}/c3_{r}_s{sd}" for a in ("source", "control_sc_hbb", "ours_hbb", "confmix")}
        ev = {a: load(d, a) for a, d in dirs.items()}
        tiles = ev["source"][0]
        assert all(list(e[0]) == list(tiles) for e in ev.values())
        cell = np.array([f"{int(np.floor(float(t.split('_')[0]) * 10))}_{int(np.floor(float(t.split('_')[1]) * 10))}" for t in tiles])
        _, idx = np.unique(cell, return_inverse=True)
        n = idx.max() + 1
        out = [f"{a} {ap(e):.2f}" for a, e in ev.items()]
        for x, y in (("ours_hbb", "confmix"), ("ours_hbb", "source"), ("confmix", "source"), ("ours_hbb", "control_sc_hbb")):
            ds = []
            for _ in range(2000):
                wt = np.bincount(rng.integers(0, n, n), minlength=n)[idx].astype(float)
                ds.append(ap(ev[x], wt) - ap(ev[y], wt))
            lo, hi = np.percentile(ds, [2.5, 97.5])
            out.append(f"{x}-{y} {ap(ev[x]) - ap(ev[y]):+.2f} [{lo:.2f}, {hi:.2f}]")
        print("R3", r, f"s{sd}", " | ".join(out), flush=True)
