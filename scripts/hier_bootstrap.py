"""Hierarchical bootstrap of the 9-run mean gain (post hoc, descriptive; review round 5): per resample, draw 3 seeds
with replacement within each region, then 0.1-degree grid cells with replacement once per region, shared by the drawn seeds (they score the same tiles).
Usage: python -I scripts/hier_bootstrap.py   (CPU only, saved evaluations)"""
import os, sys
import numpy as np
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{K}/scripts")
sys.argv = [sys.argv[0], f"{K}/data/yolo", f"{K}/work"]
import pipeline as P  # noqa: E402

RUNS = {"Dhaka": ["work", "work_s1", "work_s2"], "Punjab": ["work_pb_s0", "work_pb_s1", "work_pb_s2"],
        "Chittagong": ["work_ctg_s0", "work_ctg_s1", "work_ctg_s2"]}
load = lambda w, a: np.load(f"{K}/{w}/eval_{a}_dkT.npz", allow_pickle=True)["res"].item()["all"]
ap = lambda e, wt=None: P.ap(e[1], e[3], e[4], wt)


def stronger(ev):  # rules.md "Iteration-matched control": the stronger CA control per run, chosen on the full test set
    return max(("control_sc", "control_sc_im", "control_sc_es"), key=lambda a: ap(ev[a]))  # + "Exact-step control"


runs = {}
for reg, ws in RUNS.items():
    for w in ws:
        ev = {a: load(w, a) for a in ("fix_sc", "source", "control_sc", "control_sc_im", "control_sc_es")}
        cell = np.array([f"{int(np.floor(float(t.split('_')[0]) * 10))}_{int(np.floor(float(t.split('_')[1]) * 10))}"
                         for t in ev["source"][0]])
        _, idx = np.unique(cell, return_inverse=True)
        runs[w] = (ev, idx, stronger(ev))

rng = np.random.default_rng(0)
for base in ("source", "control", "control_sc_es"):
    pick = lambda w: {"source": "source", "control": runs[w][2]}.get(base, base)
    point = np.mean([ap(runs[w][0]["fix_sc"]) - ap(runs[w][0][pick(w)]) for ws in RUNS.values() for w in ws])
    means = []
    for _ in range(2000):
        d = []
        for ws in RUNS.values():
            n = runs[ws[0]][1].max() + 1  # cells drawn once per region and shared by its seeds (same test tiles)
            wc = np.bincount(rng.integers(0, n, n), minlength=n)
            for w in rng.choice(ws, len(ws)):
                ev, idx, _ = runs[w]
                wt = wc[idx].astype(float)
                d.append(ap(ev["fix_sc"], wt) - ap(ev[pick(w)], wt))
        means.append(np.mean(d))
    lo, hi = np.percentile(means, [2.5, 97.5])
    print(f"fix_sc - {base:7s}: 9-run mean {point:+.2f}  hierarchical 95% CI [{lo:.2f}, {hi:.2f}]", flush=True)
