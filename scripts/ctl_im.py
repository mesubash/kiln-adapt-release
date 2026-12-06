"""Iteration-matched control (rules.md "Iteration-matched control"). Usage: python scripts/ctl_im.py <data_dir> <work_dir>
Class-agnostic source-only fine-tune with epochs scaled to fix_sc's step count; evaluates on T."""
import os, sys
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{K}/scripts")
import pipeline as P  # noqa: E402  (argv: data_dir work_dir -> DATA, WORK)
from ultralytics import YOLO  # noqa: E402

n_src = len(os.listdir(f"{P.DATA}/up_train/images"))
n_pl = len(os.listdir(f"{P.WORK}/pl_A/images"))
ep = round(15 * (n_src + n_pl) / n_src)
P.say("control_sc_im", f"source tiles {n_src}, pl_A tiles {n_pl}, epochs {ep}")
src = f"{P.WORK}/runs/source/weights/best.pt"
w = P.train("control_sc_im", src, P.write_yaml("control_sc_im", [f"{P.DATA}/up_train"]), ep, single_cls=True)
store = {}
r = P.evaluate("control_sc_im_dkT", YOLO(w), f"{P.DATA}/dk_T", store)
t, dt, ds, dtp, ngt = r["all"]
P.say("control_sc_im", "CA mAP50 on T", round(P.ap(dt, dtp, ngt), 2))
