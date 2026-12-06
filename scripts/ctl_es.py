"""Exact-step control (rules.md "Exact-step control"). Usage: python scripts/ctl_es.py <data_dir> <work_dir>
fix_sc's recipe with each pseudo-labelled A tile replaced by a sampled UP train tile; 15 epochs, class-agnostic."""
import os, sys
import numpy as np
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{K}/scripts")
import pipeline as P  # noqa: E402  (argv: data_dir work_dir -> DATA, WORK)
from ultralytics import YOLO  # noqa: E402

up = sorted(os.listdir(f"{P.DATA}/up_train/images"))
n_pl = len(os.listdir(f"{P.WORK}/pl_A/images"))
seed, draw = int(os.environ.get("KILN_SEED", 0)), int(os.environ.get("KILN_ES_DRAW", 0))  # draw > 0: rules.md "Exact-step replacement draws"
rng = np.random.default_rng(seed if draw == 0 else [seed, draw])
pick = rng.choice(len(up), n_pl, replace=False)
ARM = "control_sc_es" if draw == 0 else f"control_sc_es_d{draw}"
es = f"{P.WORK}/es_up" if draw == 0 else f"{P.WORK}/es_up_d{draw}"
for k in ("images", "labels"):
    os.makedirs(f"{es}/{k}", exist_ok=True)
for i in pick:
    img = up[i]
    stem = os.path.splitext(img)[0]
    src_lab = f"{P.DATA}/up_train/labels/{stem}.txt"
    for s, d in ((f"{P.DATA}/up_train/images/{img}", f"{es}/images/es_{img}"), (src_lab, f"{es}/labels/es_{stem}.txt")):
        if os.path.exists(s) and not os.path.lexists(d):
            os.symlink(os.path.realpath(s), d)
assert len(os.listdir(f"{es}/images")) == n_pl, "D_es size differs from pl_A"
P.say(ARM, f"UP tiles {len(up)}, pl_A tiles {n_pl}, D_es tiles {n_pl}, epochs 15")
src = f"{P.WORK}/runs/source/weights/best.pt"
w = P.train(ARM, src, P.write_yaml(ARM, [f"{P.DATA}/up_train", es]), 15, single_cls=True)
store = {}
r = P.evaluate(f"{ARM}_dkT", YOLO(w), f"{P.DATA}/dk_T", store)
t, dt, ds, dtp, ngt = r["all"]
P.say(ARM, "CA mAP50 on T", round(P.ap(dt, dtp, ngt), 2))
