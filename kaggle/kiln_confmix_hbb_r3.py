# Competitor C3 (rules.md "Competitor C3: ConfMix, horizontal-box track"): YOLOv5s + ConfMix code (f4c0ef3) on horizontal boxes.
# Run 3 (rules.md "C3 run 3"): arms source, control_sc_hbb, ours_hbb, confmix (15 ep); Dhaka, Punjab, Chittagong; seeds 1-2. Class-agnostic HBB mAP50 on T.
import glob, math, json, os, shutil, subprocess, sys
import numpy as np

T, OUT = "/kaggle/tmp", "/kaggle/working"
CM = f"{T}/ConfMix"
S = 128.0
P = None  # scripts/pipeline.py (evaluator), imported in main()
REGIONS = {"dk": ("", "yolo", 976, 1114), "pb": ("TARGET=Pakistan:Punjab ONLY_TARGET=1", "yolo_pb", 7813, 7936),
           "ctg": ("TARGET=Bangladesh:Chittagong ONLY_TARGET=1", "yolo_ctg", 1619, 1495)}  # prep env, dir, A and T tiles (Mac runs)
NAMES = "['CFCBK', 'FCBK', 'Zigzag']"

# Minimal environment fixes to ConfMix f4c0ef3 (rules.md: only data-format/environment fixes, all listed)
FIXES = [
    ("utils/dataloaders.py", ".astype(np.int)", ".astype(int)", "np.int was removed in NumPy 1.24"),
    ("utils/general.py", ".astype(np.int)", ".astype(int)", "np.int was removed in NumPy 1.24"),
    ("utils/plots.py", "w, h = self.font.getsize(label)", "_, _, w, h = self.font.getbbox(label)", "ImageFont.getsize was removed in Pillow 10"),
    ("utils/loss.py", "gj.clamp_(0, gain[3] - 1), gi.clamp_(0, gain[2] - 1)", "gj.clamp_(0, int(gain[3]) - 1), gi.clamp_(0, int(gain[2]) - 1)",
     "torch>=1.12 refuses an in-place clamp of a long tensor with float bounds; same values as ints"),
    ("uda_train.py", "            callbacks.run('on_train_batch_start')\n",
     "            if imgs_s.shape[0] != imgs_t.shape[0]:\n                continue\n            callbacks.run('on_train_batch_start')\n",
     "zip(source, target loader) pairs a full batch with the other loader's partial last batch and the mix crashes on the size "
     "mismatch (run 1: all 6 ConfMix runs); skip that one batch, at most one per epoch"),
    ("train.py", "init_seeds(1 + RANK)", "init_seeds(int(os.environ.get('C3_SEED', '0')) + 1 + RANK)",
     "run 3: seeds 1-2; ConfMix hard-codes its seed; unchanged for seed 0"),
    ("uda_train.py", "init_seeds()", "init_seeds(int(os.environ.get('C3_SEED', '0')))",
     "run 3: seeds 1-2; ConfMix hard-codes its seed; unchanged for seed 0"),
    ("utils/plots.py", "w, h = self.font.getsize(text)", "_, _, w, h = self.font.getbbox(text)", "ImageFont.getsize was removed in Pillow 10"),
]
ENV_FIXES = [
    "pip install 'setuptools<81': the code imports pkg_resources, which newer setuptools no longer ships",
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1: torch>=2.6 defaults torch.load to weights_only=True, which rejects YOLOv5 checkpoints",
    "pip uninstall wandb: the code calls wandb.login() at import when wandb is installed (preinstalled on Kaggle)",
    "COCO yolov5s.pt pre-downloaded from the YOLOv5 v7.0 release, the file the code's attempt_download resolves (same bytes as v6.2), to avoid GitHub API rate limits",
    "Arial.ttf pre-downloaded to YOLOV5_CONFIG_DIR from the Ultralytics assets release (the code fetches it from ultralytics.com at run time)",
    "requirements.txt installed up front so the code's own check_requirements() does not pip-install packages mid-run",
    "data: target A tiles for uda_train.py get empty label files (the YOLOv5 loader refuses a dir without labels; A labels are never read)",
]


def run(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def patch(cm):
    for f, a, b, why in FIXES:
        s = open(f"{cm}/{f}").read()
        assert a in s, (f, a)
        open(f"{cm}/{f}", "w").write(s.replace(a, b))
        print(f"FIX {f}: {a!r} -> {b!r} x{s.count(a)} ({why})", flush=True)
    for e in ENV_FIXES:
        print("FIX", e, flush=True)


def to_hbb(src, dst, unlabelled=False):
    """OBB split dir -> YOLOv5 dir: images (symlinks), labels (cls cx cy w h, the axis-aligned box of the 4 points clipped
    to [0,1]) and quad/labels (the same box as 4 corners, the format pipeline.match reads). unlabelled: empty labels, no quad."""
    for k in ("images", "labels", "quad/labels"):
        os.makedirs(f"{dst}/{k}", exist_ok=True)
    for img in sorted(glob.glob(f"{src}/images/*.png")):
        t = os.path.basename(img)[:-4]
        os.symlink(os.path.realpath(img), f"{dst}/images/{t}.png")
        rows = []
        lf = f"{src}/labels/{t}.txt"
        for line in (open(lf) if os.path.exists(lf) and not unlabelled else []):
            v = line.split()
            if len(v) == 9:
                p = np.clip(np.array(v[1:], float).reshape(4, 2), 0, 1)
                rows.append((int(v[0]), *p.min(0), *p.max(0)))
        with open(f"{dst}/labels/{t}.txt", "w") as fh:
            fh.write("".join(f"{c} {(a + b) / 2:.6f} {(y + z) / 2:.6f} {b - a:.6f} {z - y:.6f}\n" for c, a, y, b, z in rows))
        if not unlabelled:
            with open(f"{dst}/quad/labels/{t}.txt", "w") as fh:
                fh.write("".join(f"{c} {a:.6f} {y:.6f} {b:.6f} {y:.6f} {b:.6f} {z:.6f} {a:.6f} {z:.6f}\n" for c, a, y, b, z in rows))


def predict(weights, d):
    """{tile: [(cls, conf, 4x2 corners px)]}: YOLOv5 model, conf 0.05, NMS 0.5, max 300 (as pipeline.predict), boxes clipped to the tile."""
    if CM not in sys.path:
        sys.path.insert(0, CM)
    import cv2, torch
    from models.experimental import attempt_load
    from utils.general import non_max_suppression
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    m = attempt_load(weights, map_location=dev)
    imgs = sorted(glob.glob(f"{d}/images/*.png"))
    out = {}
    for k in range(0, len(imgs), 64):
        x = np.stack([cv2.imread(f)[..., ::-1] for f in imgs[k:k + 64]]).transpose(0, 3, 1, 2)
        assert x.shape[2:] == (128, 128)
        x = torch.from_numpy(np.ascontiguousarray(x)).to(dev).float() / 255
        with torch.no_grad():
            dets = non_max_suppression(m(x)[0], 0.05, 0.5, max_det=300)
        for f, det in zip(imgs[k:k + 64], dets):
            det = det.cpu().numpy()
            det[:, :4] = det[:, :4].clip(0, S)
            out[os.path.basename(f)[:-4]] = [(int(c), float(s), np.array([[a, y], [b, y], [b, z], [a, z]]))
                                             for a, y, b, z, s, c in det]
    return out


def evaluate(tag, weights, d, work):
    """Class-agnostic HBB evaluation with pipeline.match/ap (polygon IoU of axis-aligned boxes = axis-aligned IoU)."""
    res = {"all": P.match(predict(weights, d), f"{d}/quad")}
    np.savez(f"{work}/eval_{tag}.npz", res=np.array(res, dtype=object))
    t, dt, ds, dtp, ngt = res["all"]
    m = round(P.ap(dt, dtp, ngt), 2)
    print(f"RESULT {os.path.basename(work)} {tag}: CA HBB mAP50 {m:.2f} on {len(t)} tiles, {int(ngt.sum())} gt", flush=True)
    return res, m


def shape_prior(d):
    """1st-99th percentiles (px) of box width, height and long/short aspect over d/quad (rules.md C3)."""
    W, H = [], []
    for f in glob.glob(f"{d}/quad/labels/*.txt"):
        for _, p in P.read_labels(f):
            W.append(np.ptp(p[:, 0])); H.append(np.ptp(p[:, 1]))
    W, H = np.array(W), np.array(H)
    R = np.maximum(W, H) / np.maximum(np.minimum(W, H), 1e-6)
    q = lambda x: (float(np.percentile(x, 1)), float(np.percentile(x, 99)))
    return {"width": q(W), "height": q(H), "aspect": q(R)}


def shape_ok(p, g):
    w, h = np.ptp(p[:, 0]), np.ptp(p[:, 1])
    r = max(w, h) / max(min(w, h), 1e-6)
    return all(g[k][0] <= v <= g[k][1] for k, v in (("width", w), ("height", h), ("aspect", r)))


def make_pseudo(preds, tau, g, a_dir, out):
    """Our recipe on HBB: keep score >= tau and shape prior; tiles with no kept box and max score < 0.10 are negatives; others dropped."""
    for k in ("images", "labels"):
        os.makedirs(f"{out}/{k}", exist_ok=True)
    st = {"tiles_pos": 0, "tiles_neg": 0, "tiles_dropped": 0}
    kept = {}
    for t, pr in preds.items():
        keep = [(c, p) for c, s, p in pr if s >= tau and shape_ok(p, g)]
        if not keep and max([s for _, s, _ in pr], default=0.0) >= 0.10:
            st["tiles_dropped"] += 1
            continue
        st["tiles_pos" if keep else "tiles_neg"] += 1
        os.symlink(os.path.realpath(f"{a_dir}/images/{t}.png"), f"{out}/images/{t}.png")
        with open(f"{out}/labels/{t}.txt", "w") as fh:
            for c, p in keep:
                (a, y), (b, z) = p.min(0) / S, p.max(0) / S
                fh.write(f"{c} {(a + b) / 2:.6f} {(y + z) / 2:.6f} {b - a:.6f} {z - y:.6f}\n")
        if keep:
            kept[t] = [(c, 1.0, p) for c, p in keep]
    # diagnostic only, after the labels are written: precision against the hidden A labels
    _, _, _, dtp, ngt = P.match(kept, f"{a_dir}/quad")
    st.update(boxes=len(dtp), boxes_tp_hidden=int(dtp.sum()), hidden_gt_on_kept_tiles=int(ngt.sum()))
    return st


def write_yaml(path, train, val, uda=None):
    with open(path, "w") as f:
        f.write("train:\n" + "".join(f"  - {d}/images\n" for d in train) + f"val: {val}/images\n")
        if uda:
            f.write(f"uda:\n  - {uda}/images\n")
        f.write(f"nc: 3\nnames: {NAMES}\n")
    return path


def train(script, name, weights, yaml, epochs, batch, extra=""):
    """ConfMix train.py / uda_train.py with default hyperparameters; returns last.pt (ConfMix README) or None on failure."""
    last = f"{T}/runs/{name}/weights/last.pt"
    cmd = (f"cd {CM} && {sys.executable} {script} --weights {weights} --data {yaml} --img 128 --epochs {epochs} "
           f"--batch-size {batch} --device 0 --workers 4 --project {T}/runs --name {name} --exist-ok {extra}")
    print("ARM", name, ":", cmd, flush=True)
    with open(f"{OUT}/logs/{name}.log", "w") as log:
        rc = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc or not os.path.exists(last):
        print(f"FAILED {name} rc {rc}; log tail:\n" + "".join(open(f"{OUT}/logs/{name}.log").readlines()[-30:]), flush=True)
        return None
    shutil.copy(last, f"{OUT}/weights/{name}_last.pt")
    for f in ("results.csv", "opt.yaml", "hyp.yaml"):
        if os.path.exists(f"{T}/runs/{name}/{f}"):
            shutil.copy(f"{T}/runs/{name}/{f}", f"{OUT}/logs/{name}_{f}")
    return last


def main():
    global P
    for d in (T, f"{OUT}/logs", f"{OUT}/weights"):
        os.makedirs(d, exist_ok=True)
    os.environ.update(TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", YOLOV5_CONFIG_DIR=f"{T}/cfg5", YOLO_CONFIG_DIR=f"{T}/cfg",
                      KILN_THREADS="4", KILN_DEVICE="0")
    run(f"git clone -q https://github.com/giuliomattolin/ConfMix {CM} && cd {CM} && git checkout -q f4c0ef3 && git log --oneline -1")
    run(f"{sys.executable} -m pip install -q ultralytics==8.4.215 shapely pyarrow huggingface_hub 'setuptools<81' thop -r {CM}/requirements.txt")
    run(f"{sys.executable} -m pip uninstall -q -y wandb || true")
    run(f"{sys.executable} -c 'import torch, numpy, PIL, cv2; print(\"versions torch\", torch.__version__, \"numpy\", numpy.__version__, \"Pillow\", PIL.__version__, \"cv2\", cv2.__version__)'")
    patch(CM)
    run(f"curl -sSfL --retry 5 --retry-all-errors --retry-delay 10 -o {CM}/yolov5s.pt https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt && md5sum {CM}/yolov5s.pt | grep -q 523cc152dea05959e1a07f04fb43ebcf")
    run(f"mkdir -p {T}/cfg5 && (curl -sSfL --retry 5 --retry-all-errors --retry-delay 10 -o {T}/cfg5/Arial.ttf https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.ttf || curl -sSfL --retry 5 --retry-all-errors -o {T}/cfg5/Arial.ttf https://ultralytics.com/assets/Arial.ttf)")

    SC = os.path.dirname(glob.glob("/kaggle/input/**/pipeline.py", recursive=True)[0])
    from huggingface_hub import snapshot_download
    snapshot_download("SustainabilityLabIITGN/SentinelKilnDB", repo_type="dataset", local_dir=f"{T}/hf")
    run(f"curl -sSfL -o {T}/ne.geojson https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_1_states_provinces.geojson")
    for r, (env, sub, na, nt) in REGIONS.items():
        run(f"{env} {sys.executable} -I {SC}/prep.py {T}/hf {T}/ne.geojson {T}/{sub}")
        got = (len(os.listdir(f"{T}/{sub}/dk_A/images")), len(os.listdir(f"{T}/{sub}/dk_T/images")))
        assert got == (na, nt), f"{r} A/T tiles {got} differ from the Mac runs {(na, nt)}"
    assert sum(1 for _ in open(f"{T}/yolo/tiles.csv")) == 26559, "UP/Dhaka tile count differs from the Mac runs"
    shutil.rmtree(f"{T}/hf")

    sys.argv = [sys.argv[0], f"{T}/yolo", f"{T}/pipe"]  # pipeline.py reads <data> <work> at import
    sys.path.insert(0, SC)
    import pipeline
    P = pipeline
    P.self_check()

    H = f"{T}/hbb"
    for s in ("up_train", "up_val"):
        to_hbb(f"{T}/yolo/{s}", f"{H}/{s}")
    for r, (_, sub, _, _) in REGIONS.items():
        to_hbb(f"{T}/{sub}/dk_A", f"{H}/{r}_A")
        to_hbb(f"{T}/{sub}/dk_A", f"{H}/{r}_A_unlab", unlabelled=True)
        to_hbb(f"{T}/{sub}/dk_T", f"{H}/{r}_T")
    print("HBB dirs", {d: len(os.listdir(f"{H}/{d}/images")) for d in sorted(os.listdir(H))}, flush=True)

    res = {"rule": "rules.md Competitor C3: ConfMix, horizontal-box track", "confmix_commit": "f4c0ef3",
           "fixes": [f"{f}: {a} -> {b} ({w})" for f, a, b, w in FIXES] + ENV_FIXES}
    save = lambda: json.dump(res, open(f"{OUT}/c3_results.json", "w"), indent=1)
    shared = f"{OUT}/c3_shared"
    os.makedirs(shared, exist_ok=True)
    src_yaml = write_yaml(f"{T}/src.yaml", [f"{H}/up_train"], f"{H}/up_val")
    for seed in (1, 2):
        os.environ["C3_SEED"] = str(seed)
        rs = res[f"s{seed}"] = {}
        shared = f"{OUT}/c3_shared_s{seed}"
        os.makedirs(shared, exist_ok=True)
        src = train("train.py", f"source_s{seed}", f"{CM}/yolov5s.pt", src_yaml, 40, 64)
        assert src, "source model failed"
        ctl = train("train.py", f"control_sc_hbb_s{seed}", src, src_yaml, 15, 64, "--single-cls")
        val, rs["source_upval"] = evaluate("source_upval", src, f"{H}/up_val", shared)
        tau = P.pick_tau(val)
        g = shape_prior(f"{H}/up_train")
        rs.update(tau=tau, shape_prior=g)
        print("seed", seed, "tau", tau, "shape prior", g, flush=True)
        save()
        for r in REGIONS:
            work = f"{OUT}/c3_{r}_s{seed}"
            os.makedirs(work, exist_ok=True)
            rr = rs[r] = {}
            rr["source"] = evaluate("source_dkT", src, f"{H}/{r}_T", work)[1]
            if ctl:
                rr["control_sc_hbb"] = evaluate("control_sc_hbb_dkT", ctl, f"{H}/{r}_T", work)[1]
            save()
            pl = f"{T}/pl_{r}_s{seed}"
            rr["pseudo"] = make_pseudo(predict(src, f"{H}/{r}_A"), tau, g, f"{H}/{r}_A", pl)
            ours = train("train.py", f"ours_hbb_{r}_s{seed}", src, write_yaml(f"{T}/ours_{r}_s{seed}.yaml", [f"{H}/up_train", pl], f"{H}/up_val"),
                         15, 64, "--single-cls")
            if ours:
                rr["ours_hbb"] = evaluate("ours_hbb_dkT", ours, f"{H}/{r}_T", work)[1]
            save()
            cmx = train("uda_train.py", f"confmix_{r}_s{seed}", src, write_yaml(f"{T}/uda_{r}.yaml", [f"{H}/up_train"], f"{H}/up_val", f"{H}/{r}_A_unlab"),
                        15, 16)
            if cmx:
                rr["confmix"] = evaluate("confmix_dkT", cmx, f"{H}/{r}_T", work)[1]
            save()
            print("SUMMARY", seed, r, {k: v for k, v in rr.items() if k != "pseudo"}, flush=True)
    print("DONE", json.dumps({k: {r: {a: b for a, b in v[r].items() if a != "pseudo"} for r in REGIONS if r in v} for k, v in res.items() if k.startswith("s")}), flush=True)

if __name__ == "__main__":
    main()
