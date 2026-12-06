"""Border-strip validation (rules.md). Usage: python scripts/border_strip.py"""
import glob, json, math, os
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = 111320.0
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h)), round(100 * (c + h))
def centre(la, lo, poly_px):  # 128 px chip/tile at 10 m, name = centre
    cx, cy = sum(x for x, _ in poly_px) / 4, sum(y for _, y in poly_px) / 4
    return la - (cy - 64) * 10 / M, lo + (cx - 64) * 10 / (M * math.cos(math.radians(la)))
dist = lambda a, b: math.hypot((a[0] - b[0]) * M, (a[1] - b[1]) * M * math.cos(math.radians(a[0])))
tiles, gt = [], []
for f in glob.glob(f"{K}/data/skdb_nepal/labels/*.txt"):
    la, lo = map(float, os.path.basename(f)[:-4].split("_")); tiles.append((la, lo))
    for line in open(f):
        v = list(map(float, line.split()[1:9]))
        if v: gt.append(centre(la, lo, [(v[i] * 128, v[i + 1] * 128) for i in range(0, 8, 2)]))
in_fp = lambda p: any(abs(p[0] - t[0]) * M <= 640 and abs(p[1] - t[1]) * M * math.cos(math.radians(t[0])) <= 640 for t in tiles)
det = json.load(open(f"{K}/work_nepal/nepal_detections.json"))["detections"]
D = [(centre(*map(float, t.split("_")), p), s) for t, v in det.items() for s, p in v]
D = [(p, s) for p, s in D if in_fp(p)]
chips = [tuple(map(float, os.path.basename(f)[:-4].split("_"))) for f in glob.glob(f"{K}/data/nepal/images/*.png")]
covered = lambda p: any(abs(p[0] - c[0]) * M <= 640 and abs(p[1] - c[1]) * M * math.cos(math.radians(c[0])) <= 640 for c in chips)
G = [g for g in gt if covered(g)]  # labelled kilns that our chips also cover
print(f"SKDB tiles {len(tiles)}, labelled kilns {len(gt)}, of which covered by demo chips {len(G)}")
for th in (0.25, 0.6):
    d = [p for p, s in D if s >= th]
    tp = sum(any(dist(p, g) <= 75 for g in G) for p in d)
    hit = sum(any(dist(p, g) <= 75 for p in d) for g in G)
    print(f"score>={th}: detections {len(d)}, precision {tp}/{len(d)} = {100*tp/max(len(d),1):.0f}% CI {wilson(tp,len(d))}; "
          f"recall {hit}/{len(G)} = {100*hit/max(len(G),1):.0f}% CI {wilson(hit,len(G))}")
