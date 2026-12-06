"""Component ablations (rules.md "Component ablations"). Usage: python scripts/ablate.py <data_dir> <work_dir>
Reuses the work dir's source model and τ; builds three pseudo-label variants; trains class-agnostic 15 epochs; evaluates on T."""
import json, os, sys
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{K}/scripts")
import pipeline as P  # noqa: E402  (argv: data_dir work_dir -> DATA, WORK)
from ultralytics import YOLO  # noqa: E402

src = f"{P.WORK}/runs/source/weights/best.pt"
tau = json.load(open(f"{P.WORK}/pseudo.json"))["tau"]
g = P.side_stats(f"{P.DATA}/up_train")
m = YOLO(src)
preds = P.predict(m, f"{P.DATA}/dk_A", conf=0.05)
VARIANTS = {"abl_noshape": (False, True), "abl_noneg": (True, False), "abl_plain": (False, False)}  # (shape prior, negatives)
store = {}
for name, (shape, neg) in VARIANTS.items():
    out = f"{P.WORK}/pl_{name}"
    if not os.path.exists(f"{out}/done.json"):
        os.makedirs(f"{out}/images", exist_ok=True); os.makedirs(f"{out}/labels", exist_ok=True)
        st = {"pos": 0, "neg": 0, "boxes": 0}
        for t, pr in preds.items():
            keep = [(c, p) for c, s, p in pr if s >= tau and (not shape or P.geom_ok(p, g))]
            if not keep and not (neg and max([s for _, s, _ in pr], default=0.0) < 0.10):
                continue
            st["pos" if keep else "neg"] += 1; st["boxes"] += len(keep)
            os.symlink(f"{P.DATA}/dk_A/images/{t}.png", f"{out}/images/{t}.png")
            with open(f"{out}/labels/{t}.txt", "w") as fh:
                for c, p in keep:
                    fh.write(f"{c} " + " ".join(f"{v / P.S:.6f}" for v in p.reshape(-1)) + "\n")
        json.dump(st, open(f"{out}/done.json", "w"))
    P.say(name, json.load(open(f"{out}/done.json")))
    w = P.train(name, src, P.write_yaml(name, [f"{P.DATA}/up_train", out]), 15, single_cls=True)
    r = P.evaluate(f"{name}_dkT", YOLO(w), f"{P.DATA}/dk_T", store)
    t, dt, ds, dtp, ngt = r["all"]
    P.say(name, "CA mAP50 on T", round(P.ap(dt, dtp, ngt), 2))
