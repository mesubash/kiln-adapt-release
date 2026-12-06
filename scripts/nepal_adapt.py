"""Nepal Terai demo, model step (rules.md): source model -> pseudo-labels on all Nepal chips (τ, shape prior) ->
class-agnostic fine-tune -> detections. No labels exist, so no metric; writes detections and an inspection grid.

Usage: nepal_adapt.py <kiln_repo> <nepal_dir> <work_dir>
"""
import json, os, random, sys
K, NP, W = sys.argv[1:4]
sys.path.insert(0, f"{K}/scripts")
sys.argv = [sys.argv[0], f"{K}/data/yolo", W]
import pipeline as P  # noqa: E402  (sets WORK = W; DATA = UP data for the source-side yaml)
from PIL import Image, ImageDraw  # noqa: E402
from ultralytics import YOLO  # noqa: E402

TAU = json.load(open(f"{K}/work/pseudo.json"))["tau"]
G = P.side_stats(f"{K}/data/yolo/up_train")
src = f"{K}/work/runs/source/weights/best.pt"

# pseudo-labels on all Nepal chips (same tile rules as make_pseudo, minus the hidden-label diagnostic)
pl = f"{W}/pl_nepal"
os.makedirs(f"{pl}/images", exist_ok=True); os.makedirs(f"{pl}/labels", exist_ok=True)
preds = P.predict(YOLO(src), NP, conf=0.05)
st = {"pos": 0, "neg": 0, "dropped": 0, "boxes": 0}
for t, pr in preds.items():
    keep = [(c, p) for c, s, p in pr if s >= TAU and P.geom_ok(p, G)]
    if not keep and max([s for _, s, _ in pr], default=0) >= 0.10:
        st["dropped"] += 1; continue
    st["pos" if keep else "neg"] += 1; st["boxes"] += len(keep)
    dst = f"{pl}/images/{t}.png"
    if not os.path.exists(dst):
        os.symlink(os.path.relpath(f"{NP}/images/{t}.png", f"{pl}/images"), dst)
    with open(f"{pl}/labels/{t}.txt", "w") as fh:
        for c, p in keep:
            fh.write(f"{c} " + " ".join(f"{v / P.S:.6f}" for v in p.reshape(-1)) + "\n")
print("tau", TAU, "pseudo", st, flush=True)

w = P.train("fix_sc_nepal", src, P.write_yaml("fix_sc_nepal", [f"{K}/data/yolo/up_train", pl]), 15, single_cls=True)
det = {t: [(float(s), p.tolist()) for _, s, p in pr if s >= 0.25] for t, pr in P.predict(YOLO(w), NP, conf=0.25).items()}
src_det = {t: [(float(s), p.tolist()) for _, s, p in pr if s >= 0.25] for t, pr in preds.items()}
json.dump({"tau": TAU, "pseudo": st, "detections": det}, open(f"{W}/nepal_detections.json", "w"))
n_a, n_s = sum(map(len, det.values())), sum(map(len, src_det.values()))
print("adapted detections", n_a, "on", sum(bool(v) for v in det.values()), "chips; source-only detections", n_s, flush=True)

# inspection grid: 20 random adapted detections, crop with box drawn
random.seed(0)
items = [(t, s, p) for t, v in det.items() for s, p in v]
grid = Image.new("RGB", (5 * 128, 4 * 128))
for k, (t, s, p) in enumerate(random.sample(items, min(20, len(items)))):
    im = Image.open(f"{NP}/images/{t}.png").convert("RGB")
    ImageDraw.Draw(im).polygon([tuple(x) for x in p], outline=(255, 0, 0))
    grid.paste(im, (128 * (k % 5), 128 * (k // 5)))
grid.save(f"{W}/nepal_detections_grid.png")
