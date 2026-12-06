"""Duplicate-class box test (rules.md "Duplicate-class boxes"). Usage: python scripts/dup_test.py
CA mAP50 on each region's adaptation half A (seed 0): source per-class NMS, source class-agnostic NMS, control_sc."""
import os, sys
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{K}/scripts")
sys.argv = [sys.argv[0], f"{K}/data/yolo", f"{K}/work"]
import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402

def predict(model, d, agnostic):
    import glob
    imgs = sorted(glob.glob(f"{d}/images/*.png"))
    out = {}
    for k in range(0, len(imgs), 512):
        for r in model.predict(imgs[k:k + 512], imgsz=128, conf=0.05, iou=0.5, max_det=300, batch=64, stream=True,
                               verbose=False, device=P.DEV, agnostic_nms=agnostic):
            o = r.obb
            out[os.path.splitext(os.path.basename(r.path))[0]] = [
                (int(c), float(s), p) for c, s, p in zip(o.cls.tolist(), o.conf.tolist(), o.xyxyxyxy.cpu().numpy())]
    return out

def ca(preds, d):
    t, dt, ds, dtp, ngt = P.match(preds, d)
    return P.ap(dt, dtp, ngt)

for reg, data, w in [("Chittagong", "yolo_ctg", "work_ctg_s0"), ("Dhaka", "yolo", "work"), ("Punjab", "yolo_pb", "work_pb_s0")]:
    d = f"{K}/data/{data}/dk_A"
    src = YOLO(f"{K}/{w}/runs/source/weights/best.pt")
    a, b = ca(predict(src, d, False), d), ca(predict(src, d, True), d)
    c = ca(predict(YOLO(f"{K}/{w}/runs/control_sc/weights/best.pt"), d, False), d)
    print(f"{reg:10s} A: source {a:.2f} | source+agnostic NMS {b:.2f} ({b - a:+.2f}) | control_sc {c:.2f} ({c - a:+.2f}) | "
          f"share explained {(b - a) / (c - a) if c != a else float('nan'):.2f}", flush=True)
