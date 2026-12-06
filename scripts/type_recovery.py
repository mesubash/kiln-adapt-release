"""Two-stage kiln type (rules.md): fix_sc boxes + type from the 3-class fix model (else source, else FCBK).

Usage: type_recovery.py <data_dir> <work_dir>   (CPU; prints CA and per-class AP50 for fix, two-stage, source)
"""
import sys
data, work = sys.argv[1:3]
sys.argv = [sys.argv[0], data, work]
import os  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
os.environ.setdefault("KILN_DEVICE", "cpu")
import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402

T = f"{data}/dk_T"
pr = {k: P.predict(YOLO(f"{work}/runs/{k}/weights/best.pt"), T) for k in ("fix_sc", "fix", "source")}


def typed(tile):
    out = []
    for _, s, p in pr["fix_sc"].get(tile, []):
        c = 1  # FCBK
        for k in ("fix", "source"):
            cands = [(cs, cc) for cc, cs, q in pr[k].get(tile, []) if P.iou(p, q) >= 0.3]
            if cands:
                c = max(cands)[1]
                break
        out.append((c, s, p))
    return out


two = {t: typed(t) for t in pr["fix_sc"]}
for name, preds in (("fix", pr["fix"]), ("two-stage", two), ("source", pr["source"])):
    res = {"all": P.match(preds, T)}
    line = [f"{name:10s} CA {P.ap(res['all'][1], res['all'][3], res['all'][4]):.2f}"]
    for c, n in P.NAMES.items():
        r = P.match(preds, T, c)
        line.append(f"{n} {P.ap(r[1], r[3], r[4]):.2f}")
    print(work.rstrip('/').split('/')[-1], " ".join(line), flush=True)
