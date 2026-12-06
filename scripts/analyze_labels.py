"""Compare pseudo-label sets (e.g. round 1 vs round 2) against the hidden A labels: per class, per box size, tile overlap.

Usage: analyze_labels.py <data_dir> <pl_dir_1> <pl_dir_2>
"""
import collections, glob, os, sys
import numpy as np
from shapely.geometry import Polygon

NAMES = {0: "CFCBK", 1: "FCBK", 2: "Zigzag"}
S = 128.0


def read(path):
    out = []
    for l in open(path).read().split("\n"):
        if l.strip():
            v = l.split(); out.append((int(v[0]), np.array(v[1:], float).reshape(4, 2) * S))
    return out


def iou(a, b):
    pa, pb = Polygon(a), Polygon(b)
    return pa.intersection(pb).area / max(pa.union(pb).area, 1e-9)


def stats(data, pl):
    st = collections.Counter(); tiles = set()
    for f in glob.glob(f"{pl}/labels/*.txt"):
        t = os.path.basename(f)[:-4]; tiles.add(t)
        gt = read(f"{data}/dk_A/labels/{t}.txt"); used = set()
        for c, p in read(f):
            area = Polygon(p).area
            size = "small" if area < 40 else "medium" if area < 80 else "large"
            hit = next((j for j, (gc, q) in enumerate(gt) if j not in used and iou(p, q) >= 0.5), None)
            st[("box", NAMES[c])] += 1; st[("box", size)] += 1
            if hit is not None:
                used.add(hit); st[("tp", NAMES[c])] += 1; st[("tp", size)] += 1
                st[("cls_ok", NAMES[c])] += gt[hit][0] == c
        st["missed_gt_on_tile"] += len(gt) - len(used)
        st["neg_tiles"] += not read(f)
    return st, tiles


data, a, b = sys.argv[1:4]
(sa, ta), (sb, tb) = stats(data, a), stats(data, b)
print(f"tiles: r1 {len(ta)}, r2 {len(tb)}, both {len(ta & tb)}, only r2 {len(tb - ta)}")
for k in ["CFCBK", "FCBK", "Zigzag", "small", "medium", "large"]:
    fa, fb = sa[("box", k)], sb[("box", k)]
    print(f"{k:7s} boxes r1 {fa:4d} prec {sa[('tp', k)] / max(fa, 1):.2f} | r2 {fb:4d} prec {sb[('tp', k)] / max(fb, 1):.2f}"
          + (f" | class right r1 {sa[('cls_ok', k)] / max(sa[('tp', k)], 1):.2f} r2 {sb[('cls_ok', k)] / max(sb[('tp', k)], 1):.2f}" if k in NAMES.values() else ""))
print("negative tiles r1", sa["neg_tiles"], "r2", sb["neg_tiles"], "| hidden kilns left unlabelled on kept tiles r1", sa["missed_gt_on_tile"], "r2", sb["missed_gt_on_tile"])
