"""Both imagery pipelines on the same 111 border-strip kilns (rules.md follow-up 2). CPU. Usage: python scripts/border_same_kilns.py"""
import glob, json, math, os, sys
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{K}/scripts")
sys.argv = [sys.argv[0], f"{K}/data/skdb_border", "/tmp"]
import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402
P.DEV = "cpu"
M = 111320.0
def centre(la, lo, pts):
    cx, cy = sum(x for x, _ in pts) / 4, sum(y for _, y in pts) / 4
    return la - (cy - 64) * 10 / M, lo + (cx - 64) * 10 / (M * math.cos(math.radians(la)))
dist = lambda a, b: math.hypot((a[0] - b[0]) * M, (a[1] - b[1]) * M * math.cos(math.radians(a[0])))
box = lambda p, c: abs(p[0] - c[0]) * M <= 640 and abs(p[1] - c[1]) * M * math.cos(math.radians(c[0])) <= 640
chips = [tuple(map(float, os.path.basename(f)[:-4].split("_"))) for f in glob.glob(f"{K}/data/nepal/images/*.png")]
G = []
for f in glob.glob(f"{K}/data/skdb_nepal/labels/*.txt"):
    la, lo = map(float, os.path.basename(f)[:-4].split("_"))
    for line in open(f):
        v = list(map(float, line.split()[1:9]))
        if v:
            g = centre(la, lo, [(v[i] * 128, v[i + 1] * 128) for i in range(0, 8, 2)])
            if any(box(g, c) for c in chips): G.append(g)
preds = P.predict(YOLO(f"{K}/work_nepal/runs/fix_sc_nepal/weights/best.pt"), f"{K}/data/skdb_border/dk_T", conf=0.25)
D = [centre(*map(float, t.split("_")), p) for t, v in preds.items() for _, s, p in v]
hit = sum(any(dist(d, g) <= 75 for d in D) for g in G)
print(f"SKDB imagery, same {len(G)} kilns: recall {hit}/{len(G)} = {100 * hit / len(G):.0f}%")
