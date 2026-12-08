"""Paired bootstrap (CELL_RUNS=yolo11s for the larger model) over 0.1-degree grid cells (spatial block bootstrap), from saved test evaluations.
Usage: python scripts/cell_bootstrap.py   (no model runs; CPU only)"""
import os, sys
import numpy as np
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{K}/scripts")
sys.argv = [sys.argv[0], f"{K}/data/yolo", f"{K}/work"]
import pipeline as P  # noqa: E402

RUNS = {"Dhaka": ["work", "work_s1", "work_s2"], "Punjab": ["work_pb_s0", "work_pb_s1", "work_pb_s2"],
        "Chittagong": ["work_ctg_s0", "work_ctg_s1", "work_ctg_s2"]}
if os.environ.get("CELL_RUNS") == "rajshahi":
    RUNS = {"Rajshahi": ["work_raj_s0", "work_raj_s1", "work_raj_s2"]}
if os.environ.get("CELL_RUNS") == "raj11m":  # Kaggle YOLO11m Rajshahi (rules.md "Final configuration and Rajshahi confirmation")
    RUNS = {"Rajshahi (11m)": [f"kaggle/out_raj11m/m_raj_s{i}" for i in range(3)]}
if os.environ.get("CELL_RUNS") == "raj11m_es":  # rules.md "Exact-step control, Rajshahi YOLO11m"
    RUNS = {"Rajshahi (11m)": [f"kaggle/out_raj11m_es/m_raj_s{i}" for i in range(3)]}
if os.environ.get("CELL_RUNS") == "khulna":  # rules.md "Fifth region: Khulna confirmation"
    RUNS = {"Khulna (11m)": [f"kaggle/out_khulna_11m/m_khu_s{i}" for i in range(3)], "Khulna (11n)": [f"kaggle/out_khulna_11n/n_khu_s{i}" for i in range(3)]}
if os.environ.get("CELL_RUNS") == "yolo11s":
    RUNS = {"Dhaka (11s)": [f"work_yolo11s_var/s_dk_s{i}" for i in range(3)], "Punjab (11s)": [f"work_yolo11s_var/s_pb_s{i}" for i in range(3)]}
PAIRS = [("fix_sc", "source"), ("fix_sc", "control_sc")]
if os.environ.get("CELL_PAIRS") == "esd":  # rules.md "Exact-step replacement draws, Chittagong"
    RUNS = {"Chittagong": ["work_ctg_s0", "work_ctg_s1", "work_ctg_s2"]}
    PAIRS = [("fix_sc", "control_sc_es"), ("fix_sc", "control_sc_es_d1"), ("fix_sc", "control_sc_es_d2")]
if os.environ.get("CELL_PAIRS") == "es":  # rules.md "Exact-step control"
    PAIRS = [("fix_sc", "control_sc_es"), ("control_sc_es", "control_sc")]
if os.environ.get("CELL_PAIRS") == "im":  # rules.md "Iteration-matched control"
    PAIRS = [("fix_sc", "control_sc_im"), ("control_sc_im", "control_sc")]
load = lambda w, a: np.load(f"{K}/{w}/eval_{a}_dkT.npz", allow_pickle=True)["res"].item()["all"]
rng = np.random.default_rng(0)
for reg, ws in RUNS.items():
    for w in ws:
        ev = {a: load(w, a) for a in sorted({"source"} | {a for p in PAIRS for a in p})}
        tiles = ev["source"][0]
        assert all(list(e[0]) == list(tiles) for e in ev.values())
        cell = np.array([f"{int(np.floor(float(t.split('_')[0]) * 10))}_{int(np.floor(float(t.split('_')[1]) * 10))}" for t in tiles])
        cells, idx = np.unique(cell, return_inverse=True)
        out = []
        for x, y in PAIRS:
            ex, ey = ev[x], ev[y]
            d0 = P.ap(ex[1], ex[3], ex[4]) - P.ap(ey[1], ey[3], ey[4])
            ds = []
            for _ in range(2000):
                wc = np.bincount(rng.integers(0, len(cells), len(cells)), minlength=len(cells))
                wt = wc[idx].astype(float)
                ds.append(P.ap(ex[1], ex[3], ex[4], wt) - P.ap(ey[1], ey[3], ey[4], wt))
            lo, hi = np.percentile(ds, [2.5, 97.5])
            out.append(f"{x}-{y} {d0:+.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"{reg:10s} {w:12s} cells {len(cells):3d}  " + "  ".join(out), flush=True)
