"""Corrected border-strip comparison (rules.md "Border-strip correction"): deduplicated kilns, one-to-one matching. CPU.
Usage: python scripts/border_dedup.py"""
import glob, io, json, contextlib, os, runpy, sys
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(f"{K}/scripts/border_strip.py")
G, D, dist, wilson = g["G"], g["D"], g["dist"], g["wilson"]
def dedup(pts, r=30):
    out = []
    for p in pts:
        if all(dist(p, q) > r for q in out): out.append(p)
    return out
def match(det, gt):
    pairs = sorted((dist(p, q), i, j) for i, p in enumerate(det) for j, q in enumerate(gt) if dist(p, q) <= 75)
    ui, uj = set(), set()
    for _, i, j in pairs:
        if i not in ui and j not in uj: ui.add(i); uj.add(j)
    return len(ui)
Gu = dedup(G)
out = {"labelled_raw": len(G), "labelled_unique": len(Gu)}
for th in (0.25, 0.6):
    d = dedup([p for p, s in D if s >= th]); m = match(d, Gu)
    out[f"ours_{th}"] = {"det": len(d), "tp": m, "precision_ci": wilson(m, len(d)), "recall_ci": wilson(m, len(Gu))}
sys.argv = [sys.argv[0], f"{K}/data/skdb_border", "/tmp"]
sys.path.insert(0, f"{K}/scripts")
import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402
P.DEV = "cpu"
centre = g["centre"]
preds = P.predict(YOLO(f"{K}/work_nepal/runs/fix_sc_nepal/weights/best.pt"), f"{K}/data/skdb_border/dk_T", conf=0.25)
Ds = dedup([centre(*map(float, t.split("_")), p) for t, v in preds.items() for _, s, p in v])
m = match(Ds, Gu)
out["skdb_same_kilns"] = {"tp": m, "recall_ci": wilson(m, len(Gu))}
print(json.dumps(out, indent=1))
