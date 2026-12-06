"""Competitor C2: mean-teacher-style iterative self-training (rules.md). Usage: python scripts/mean_teacher.py <data_dir> <work_dir>
Env KILN_SEED, KILN_DEVICE, MT_EPOCHS (default 15). Needs <work_dir>/runs/source/weights/best.pt."""
import json, os, shutil, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402
E = int(os.environ.get("MT_EPOCHS", "15"))
RECAL = os.environ.get("MT_RECAL") == "1"  # C2b: recalibrate tau on UP val each epoch
TAG = "mtb" if RECAL else "mt"
src = f"{P.WORK}/runs/source/weights/best.pt"
tau = P.pick_tau(P.evaluate("source_upval", YOLO(src), f"{P.DATA}/up_val", {}))
os.makedirs(f"{P.WORK}/{TAG}", exist_ok=True)
teacher_w = f"{P.WORK}/{TAG}/teacher.pt"; shutil.copy(src, teacher_w)
student_w = src
for e in range(E):
    if RECAL and e > 0:
        tau = P.pick_tau(P.evaluate(f"{TAG}_upval_e{e}", YOLO(teacher_w), f"{P.DATA}/up_val", {}))
    out = f"{P.WORK}/{TAG}/pl"; shutil.rmtree(out, ignore_errors=True)
    os.makedirs(f"{out}/images"); os.makedirs(f"{out}/labels")
    n = 0
    for t, pr in P.predict(YOLO(teacher_w), f"{P.DATA}/dk_A", conf=0.05).items():
        keep = [p for c, s, p in pr if s >= tau]
        if not keep:
            continue
        os.symlink(f"{P.DATA}/dk_A/images/{t}.png", f"{out}/images/{t}.png")
        with open(f"{out}/labels/{t}.txt", "w") as fh:
            for p in keep:
                fh.write("0 " + " ".join(f"{v / P.S:.6f}" for v in p.reshape(-1)) + "\n"); n += 1
    name = f"{TAG}_e{e}"
    shutil.rmtree(f"{P.WORK}/runs/{name}", ignore_errors=True)
    YOLO(student_w).train(data=P.write_yaml(name, [f"{P.DATA}/up_train", out]), epochs=1, name=name,
                          single_cls=True, warmup_epochs=0, **P.COMMON)
    student_w = f"{P.WORK}/runs/{name}/weights/last.pt"
    ck_t, ck_s = torch.load(teacher_w, weights_only=False), torch.load(student_w, weights_only=False)
    ts, ss = ck_t["model"].float().state_dict(), ck_s["model"].float().state_dict()
    for k, v in ts.items():
        if v.dtype.is_floating_point and k in ss and ss[k].shape == v.shape:
            v.mul_(0.9).add_(ss[k], alpha=0.1)
    ck_t["model"].load_state_dict(ts); ck_t["ema"] = None
    torch.save(ck_t, teacher_w)
    P.say(f"{TAG} epoch {e}: tau {tau} pseudo boxes {n}")
r = P.evaluate(f"{TAG}_dkT", YOLO(teacher_w), f"{P.DATA}/dk_T", {})
P.say(f"{TAG} CA mAP50 on T", round(P.ap(r["all"][1], r["all"][3], r["all"][4]), 2))
json.dump({"tau": tau, "epochs": E}, open(f"{P.WORK}/{TAG}/config.json", "w"))
