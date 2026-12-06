"""Second class-agnostic round (rules.md I2). Usage: python scripts/r2sc.py <data_dir> <work_dir>
Pseudo-labels from the work dir's fix_sc model (τ recalibrated on UP val), class-agnostic fine-tune from source weights."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402
store = {}
m1 = YOLO(f"{P.WORK}/runs/fix_sc/weights/best.pt")
tau = P.pick_tau(P.evaluate("fix_sc_upval", m1, f"{P.DATA}/up_val", store))
st = P.make_pseudo(m1, tau, P.side_stats(f"{P.DATA}/up_train"), f"{P.WORK}/pl_A_r2sc")
json.dump({"tau": tau, "pseudo": st}, open(f"{P.WORK}/pseudo_r2sc.json", "w"))
P.say("r2sc tau", tau, "pseudo", st)
w = P.train("fix_sc_r2", f"{P.WORK}/runs/source/weights/best.pt", P.write_yaml("fix_sc_r2", [f"{P.DATA}/up_train", f"{P.WORK}/pl_A_r2sc"]), 15, single_cls=True)
r = P.evaluate("fix_sc_r2_dkT", YOLO(w), f"{P.DATA}/dk_T", store)
P.say("fix_sc_r2 CA mAP50 on T", round(P.ap(r["all"][1], r["all"][3], r["all"][4]), 2))
