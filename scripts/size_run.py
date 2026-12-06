"""Model-size check (rules.md I1 amendment): source, control_sc, fix_sc for one region/seed with a given model. Usage: size_run.py <data> <work>
Env: KILN_MODEL, KILN_SEED, KILN_DEVICE. Writes eval npz + metrics.json in <work>."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402
store = {}
src = P.train("source", P.MODEL, P.write_yaml("src", [f"{P.DATA}/up_train"]), 40)
m = YOLO(src)
tau = P.pick_tau(P.evaluate("source_upval", m, f"{P.DATA}/up_val", store))
g = P.side_stats(f"{P.DATA}/up_train")
st = P.make_pseudo(m, tau, g, f"{P.WORK}/pl_A")
json.dump({"tau": tau, "pseudo": st}, open(f"{P.WORK}/pseudo.json", "w"))
P.evaluate("source_dkT", m, f"{P.DATA}/dk_T", store)
for name, dirs in [("control_sc", [f"{P.DATA}/up_train"]), ("fix_sc", [f"{P.DATA}/up_train", f"{P.WORK}/pl_A"])]:
    w = P.train(name, src, P.write_yaml(name, dirs), 15, single_cls=True)
    P.evaluate(f"{name}_dkT", YOLO(w), f"{P.DATA}/dk_T", store)
out = {k: round(P.ap(v["all"][1], v["all"][3], v["all"][4]), 2) for k, v in store.items()}
json.dump(out, open(f"{P.WORK}/metrics.json", "w"))
print("RESULT", os.path.basename(P.WORK), out, flush=True)
