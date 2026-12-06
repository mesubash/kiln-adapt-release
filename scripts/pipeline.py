"""UP -> Dhaka adaptation test for SentinelKilnDB (rules.md). Steps skip if their output exists.

Usage: python pipeline.py <data_dir> <work_dir>
"""
import csv, glob, json, os, sys, time
import numpy as np
import torch
from shapely.geometry import Polygon
from ultralytics import YOLO

DEV = os.environ.get("KILN_DEVICE", "cpu")
THREADS = int(os.environ.get("KILN_THREADS", "24"))
torch.set_num_threads(THREADS)
DATA, WORK = sys.argv[1:3]
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)
NAMES = {0: "CFCBK", 1: "FCBK", 2: "Zigzag"}
S = 128.0
BUDGET_H = 8.0
MODEL = os.environ.get("KILN_MODEL", "yolo11n-obb.pt")  # starting weights; nano for all main runs
COMMON = dict(imgsz=128, batch=64, device=DEV, workers=8, seed=int(os.environ.get("KILN_SEED", "0")), deterministic=True,
              plots=False, amp=False, exist_ok=True, project=f"{WORK}/runs", verbose=False)
log = open(f"{WORK}/progress.log", "a")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, file=log, flush=True)


def write_yaml(name, train_dirs):
    for d in train_dirs:  # a broken symlink is skipped silently by the trainer; fail loudly instead
        bad = [f for f in glob.glob(f"{d}/images/*") if not os.path.exists(f)]
        assert not bad, f"{len(bad)} missing training images in {d}, e.g. {bad[0]}"
    p = f"{WORK}/{name}.yaml"
    with open(p, "w") as f:
        f.write("train:\n" + "".join(f"  - {d}/images\n" for d in train_dirs))
        f.write(f"val: {DATA}/up_val/images\nnames:\n" + "".join(f"  {k}: {v}\n" for k, v in NAMES.items()))
    return p


def train(name, weights, yaml, epochs, **kw):
    best = f"{WORK}/runs/{name}/weights/best.pt"
    if os.path.exists(best):
        return best
    t = time.time()
    YOLO(weights).train(data=yaml, epochs=epochs, name=name, **{**COMMON, **kw})
    say(f"trained {name} {epochs} ep in {(time.time()-t)/3600:.2f} h")
    return best


# ---------- evaluation ----------
def read_labels(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            v = line.split()
            if len(v) == 9:
                out.append((int(v[0]), np.array(v[1:], float).reshape(4, 2) * S))
    return out


def iou(a, b):
    pa, pb = Polygon(a), Polygon(b)
    if not (pa.is_valid and pb.is_valid):
        pa, pb = pa.buffer(0), pb.buffer(0)
    inter = pa.intersection(pb).area
    return inter / (pa.area + pb.area - inter + 1e-9)


def predict(model, d, conf=0.05):
    """{tile: [(cls, conf, poly px)]} for every image in d/images."""
    imgs = sorted(glob.glob(f"{d}/images/*.png"))
    out = {}
    for k in range(0, len(imgs), 512):  # chunks: a list source is loaded as one batch on CUDA (7.8k Punjab tiles OOM a T4)
        for r in model.predict(imgs[k:k + 512], imgsz=128, conf=conf, iou=0.5, max_det=300, batch=64,
                               stream=True, verbose=False, device=DEV):
            stem = os.path.splitext(os.path.basename(r.path))[0]
            o = r.obb
            out[stem] = [(int(c), float(s), p) for c, s, p in
                         zip(o.cls.tolist(), o.conf.tolist(), o.xyxyxyxy.cpu().numpy())]
    return out


def match(preds, d, cls=None):
    """Per-detection (tile index, score, tp) and per-tile gt counts, class-agnostic if cls None."""
    tiles = sorted(preds)
    det_t, det_s, det_tp, ngt = [], [], [], np.zeros(len(tiles))
    for i, t in enumerate(tiles):
        gt = [p for c, p in read_labels(f"{d}/labels/{t}.txt") if cls is None or c == cls]
        pr = sorted([x for x in preds[t] if cls is None or x[0] == cls], key=lambda x: -x[1])
        ngt[i] = len(gt)
        used = set()
        for _, s, p in pr:
            best, bj = 0.5, -1
            for j, g in enumerate(gt):
                if j not in used:
                    v = iou(p, g)
                    if v >= best:
                        best, bj = v, j
            if bj >= 0:
                used.add(bj)
            det_t.append(i); det_s.append(s); det_tp.append(bj >= 0)
    o = np.argsort(-np.array(det_s), kind="stable")
    return tiles, np.array(det_t, int)[o], np.array(det_s)[o], np.array(det_tp, float)[o], ngt


def ap(det_t, det_tp, ngt, w=None):
    """COCO 101-point AP50; w = per-tile bootstrap counts (None = all ones)."""
    if w is None:
        w = np.ones(len(ngt))
    dw = w[det_t]
    n = (w * ngt).sum()
    if n == 0:
        return float("nan")
    tp = np.cumsum(dw * det_tp)
    fp = np.cumsum(dw * (1 - det_tp))
    rec = tp / n
    prec = tp / np.maximum(tp + fp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    out = 0.0
    for r in np.linspace(0, 1, 101):
        k = np.searchsorted(rec, r, side="left")
        out += prec[k] if k < len(prec) else 0.0
    return 100 * out / 101


def self_check():
    sq = np.array([[10, 10], [20, 10], [20, 20], [10, 20]], float)
    assert abs(iou(sq, sq) - 1) < 1e-6
    det_t, det_tp, ngt = np.array([0, 1]), np.array([1.0, 1.0]), np.array([1.0, 1.0])
    assert abs(ap(det_t, det_tp, ngt) - 100) < 1e-6
    assert abs(ap(np.array([0, 1]), np.array([0.0, 1.0]), ngt) - 50 * 51 / 101) < 1e-6


def evaluate(tag, model, d, store):
    f = f"{WORK}/eval_{tag}.npz"
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        store[tag] = z["res"].item()
        return store[tag]
    preds = predict(model, d)
    res = {"all": match(preds, d)}
    for c in NAMES:
        res[c] = match(preds, d, c)
    np.savez(f, res=np.array(res, dtype=object))
    store[tag] = res
    t, dt, ds, dtp, ngt = res["all"]
    say(f"{tag}: CA mAP50 {ap(dt, dtp, ngt):.2f} on {len(t)} tiles, {int(ngt.sum())} gt")
    return res


# ---------- pseudo-labels ----------
def side_stats(d):
    L, Sh = [], []
    for f in glob.glob(f"{d}/labels/*.txt"):
        for _, p in read_labels(f):
            e = [np.linalg.norm(p[i] - p[(i + 1) % 4]) for i in range(4)]
            L.append(max(e)); Sh.append(min(e))
    L, Sh = np.array(L), np.array(Sh)
    R = L / np.maximum(Sh, 1e-6)
    q = lambda x: (float(np.percentile(x, 1)), float(np.percentile(x, 99)))
    return {"long": q(L), "short": q(Sh), "ratio": q(R)}


def pick_tau(val_res):
    _, dt, ds, dtp, _ = val_res["all"]
    for t in np.arange(0.05, 0.96, 0.01):
        m = ds >= t
        if m.sum() and dtp[m].mean() >= 0.90:
            return float(round(t, 2))
    return 0.95


def geom_ok(p, g):
    e = [np.linalg.norm(p[i] - p[(i + 1) % 4]) for i in range(4)]
    l, s = max(e), min(e)
    r = l / max(s, 1e-6)
    return g["long"][0] <= l <= g["long"][1] and g["short"][0] <= s <= g["short"][1] and g["ratio"][0] <= r <= g["ratio"][1]


def make_pseudo(model, tau, g, out, clean=False):
    if os.path.exists(f"{out}/done.json"):
        return json.load(open(f"{out}/done.json"))
    os.makedirs(f"{out}/images", exist_ok=True)
    os.makedirs(f"{out}/labels", exist_ok=True)
    preds = predict(model, f"{DATA}/dk_A", conf=0.05)
    st = {"tiles_pos": 0, "tiles_neg": 0, "tiles_dropped": 0, "boxes": 0, "boxes_tp_hidden": 0, "hidden_gt_on_kept_tiles": 0}
    for t, pr in preds.items():
        keep = [(c, p) for c, s, p in pr if s >= tau and geom_ok(p, g)]
        mx = max([s for _, s, _ in pr], default=0.0)
        # clean-tile rule (rules.md): an uncertain detection not covered by a kept box may be an unlabelled kiln -> drop tile
        if clean and keep and any(0.10 <= s < tau and not any(iou(p, q) >= 0.5 for _, q in keep) for _, s, p in pr):
            st["tiles_dropped"] += 1
            continue
        if keep:
            st["tiles_pos"] += 1
        elif mx < 0.10:
            st["tiles_neg"] += 1
        else:
            st["tiles_dropped"] += 1
            continue
        os.symlink(f"{DATA}/dk_A/images/{t}.png", f"{out}/images/{t}.png")
        with open(f"{out}/labels/{t}.txt", "w") as fh:
            for c, p in keep:
                fh.write(f"{c} " + " ".join(f"{v / S:.6f}" for v in p.reshape(-1)) + "\n")
        # diagnostic only, after the labels are written: precision against hidden labels
        gt = [q for _, q in read_labels(f"{DATA}/dk_A/labels/{t}.txt")]
        st["hidden_gt_on_kept_tiles"] += len(gt)
        used = set()
        for _, p in keep:
            st["boxes"] += 1
            for j, q in enumerate(gt):
                if j not in used and iou(p, q) >= 0.5:
                    used.add(j); st["boxes_tp_hidden"] += 1
                    break
    json.dump(st, open(f"{out}/done.json", "w"))
    return st


def adabn(weights):
    y = YOLO(weights)
    m = y.model.float()
    bns = [x for x in m.modules() if isinstance(x, torch.nn.BatchNorm2d)]
    for b in bns:
        b.reset_running_stats(); b.momentum = None
    m.eval()
    for b in bns:
        b.train()
    from PIL import Image
    imgs = sorted(glob.glob(f"{DATA}/dk_A/images/*.png"))
    with torch.no_grad():
        for i in range(0, len(imgs), 64):
            x = np.stack([np.asarray(Image.open(p).convert("RGB"), np.float32) / 255 for p in imgs[i:i + 64]])
            m(torch.from_numpy(x).permute(0, 3, 1, 2).contiguous())
    m.eval()
    return y


def main():
    self_check()
    say("start, threads", THREADS)
    store = {}
    src_yaml = write_yaml("src", [f"{DATA}/up_train"])
    plan_f = f"{WORK}/plan.json"
    if not os.path.exists(plan_f):
        t = time.time()
        YOLO(MODEL).train(data=src_yaml, epochs=1, name="timing", **COMMON)
        ep_h = (time.time() - t) / 3600
        # tiers: planned, reduced, minimal; minimal may use up to 24 h (shared, loaded server)
        plan = {"epoch_h": ep_h, "needs_gpu": True}
        for src_e, ft_e, cap in ((40, 15, BUDGET_H), (20, 8, BUDGET_H), (10, 4, 24.0)):
            if ep_h * (src_e + 2 * ft_e) * 1.15 <= cap:  # 15% for eval and pseudo-labelling
                plan = {"epoch_h": ep_h, "src": src_e, "ft": ft_e, "reduced": src_e < 40}
                break
        json.dump(plan, open(plan_f, "w"))
    plan = json.load(open(plan_f))
    say("plan", plan)
    if plan.get("needs_gpu"):
        say("NEEDS-GPU")
        open(f"{WORK}/results.md", "w").write(
            f"# Kiln UP->Dhaka results\n\nVerdict: NEEDS-GPU. One YOLO11n-OBB epoch took {plan['epoch_h']:.2f} h on the shared CPU server; "
            "even 10+4+4 epochs would exceed 24 h.\n")
        return

    src = train("source", MODEL, src_yaml, plan["src"])
    m_src = YOLO(src)
    evaluate("source_upval", m_src, f"{DATA}/up_val", store)
    evaluate("source_uptest", m_src, f"{DATA}/up_test", store)
    evaluate("source_dkA", m_src, f"{DATA}/dk_A", store)
    evaluate("source_dkT", m_src, f"{DATA}/dk_T", store)

    tau = pick_tau(store["source_upval"])
    g = side_stats(f"{DATA}/up_train")
    st = make_pseudo(m_src, tau, g, f"{WORK}/pl_A")
    say("tau", tau, "geom", g, "pseudo", st)
    json.dump({"tau": tau, "geom": g, "pseudo": st}, open(f"{WORK}/pseudo.json", "w"))

    evaluate("adabn_dkT", adabn(src), f"{DATA}/dk_T", store)

    ctl = train("control", src, write_yaml("ctl", [f"{DATA}/up_train"]), plan["ft"])
    evaluate("control_dkT", YOLO(ctl), f"{DATA}/dk_T", store)
    evaluate("control_uptest", YOLO(ctl), f"{DATA}/up_test", store)
    fix = train("fix", src, write_yaml("fix", [f"{DATA}/up_train", f"{WORK}/pl_A"]), plan["ft"])
    evaluate("fix_dkT", YOLO(fix), f"{DATA}/dk_T", store)
    evaluate("fix_uptest", YOLO(fix), f"{DATA}/up_test", store)

    # variants (rules.md "Class-agnostic and clean-tile pseudo-labels"): KILN_VARIANTS=clean,sc
    variants = [v for v in os.environ.get("KILN_VARIANTS", "").split(",") if v]
    if variants:
        st_c = make_pseudo(m_src, tau, g, f"{WORK}/pl_A_clean", clean=True)
        say("clean pseudo", st_c)
        json.dump({"tau": tau, "pseudo": st_c}, open(f"{WORK}/pseudo_clean.json", "w"))
        arms = {"fix_clean": ([f"{DATA}/up_train", f"{WORK}/pl_A_clean"], {}),
                "control_sc": ([f"{DATA}/up_train"], {"single_cls": True}),
                "fix_sc": ([f"{DATA}/up_train", f"{WORK}/pl_A"], {"single_cls": True}),
                "fix_clean_sc": ([f"{DATA}/up_train", f"{WORK}/pl_A_clean"], {"single_cls": True})}
        keep_arms = os.environ.get("KILN_ARMS")  # optional subset, e.g. "control_sc,fix_sc,fix_clean_sc"
        for name, (dirs, kw) in arms.items():
            if keep_arms and name not in keep_arms.split(","):
                continue
            w = train(name, src, write_yaml(name, dirs), plan["ft"], **kw)
            evaluate(f"{name}_dkT", YOLO(w), f"{DATA}/dk_T", store)
            evaluate(f"{name}_uptest", YOLO(w), f"{DATA}/up_test", store)

    # iterative pseudo-labelling (rules.md): round r labels come from the round r-1 model, training restarts from source
    rounds, prev, prev_tag = int(os.environ.get("KILN_ROUNDS", "1")), fix, "fix"
    for r in range(2, rounds + 1):
        m_prev = YOLO(prev)
        tau_r = pick_tau(evaluate(f"{prev_tag}_upval", m_prev, f"{DATA}/up_val", store))
        st_r = make_pseudo(m_prev, tau_r, g, f"{WORK}/pl_A_r{r}")
        say(f"round {r} tau", tau_r, "pseudo", st_r)
        json.dump({"tau": tau_r, "pseudo": st_r}, open(f"{WORK}/pseudo_r{r}.json", "w"))
        prev_tag = f"fix_r{r}"
        prev = train(prev_tag, src, write_yaml(prev_tag, [f"{DATA}/up_train", f"{WORK}/pl_A_r{r}"]), plan["ft"])
        evaluate(f"{prev_tag}_dkT", YOLO(prev), f"{DATA}/dk_T", store)
        evaluate(f"{prev_tag}_uptest", YOLO(prev), f"{DATA}/up_test", store)

    # summary + paired bootstrap over T tiles
    rows = []
    for tag, r in store.items():
        t, dt, ds, dtp, ngt = r["all"]
        row = {"arm": tag, "tiles": len(t), "gt": int(ngt.sum()), "ca_map50": round(ap(dt, dtp, ngt), 2)}
        for c, n in NAMES.items():
            _, a, _, b, g2 = r[c]
            row[f"ap50_{n}"] = round(ap(a, b, g2), 2)
        rows.append(row)
    with open(f"{WORK}/metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # all-Dhaka source number (A + T pooled) for comparison with the paper's 51.49
    a, tt = store["source_dkA"]["all"], store["source_dkT"]["all"]
    off = len(a[0])
    dt = np.concatenate([a[1], tt[1] + off]); ds = np.concatenate([a[2], tt[2]]); dtp = np.concatenate([a[3], tt[3]])
    o = np.argsort(-ds, kind="stable")
    all_dk = ap(dt[o], dtp[o], np.concatenate([a[4], tt[4]]))

    rng = np.random.default_rng(0)
    base, fx, ab = store["control_dkT"]["all"], store["fix_dkT"]["all"], store["adabn_dkT"]["all"]
    src_t = store["source_dkT"]["all"]
    assert base[0] == fx[0] == ab[0] == src_t[0]
    n = len(base[0])
    deltas = {"fix-control": [], "fix-source": [], "adabn-source": [], "control-source": []}
    pairs = {"fix-control": (fx, base), "fix-source": (fx, src_t), "adabn-source": (ab, src_t), "control-source": (base, src_t)}
    for r in range(2, int(os.environ.get("KILN_ROUNDS", "1")) + 1):
        xr = store[f"fix_r{r}_dkT"]["all"]
        assert xr[0] == base[0]
        pairs.update({f"fix_r{r}-fix": (xr, fx), f"fix_r{r}-source": (xr, src_t), f"fix_r{r}-control": (xr, base)})
    if os.environ.get("KILN_VARIANTS"):
        V = {k: store[f"{k}_dkT"]["all"] for k in ("fix_clean", "control_sc", "fix_sc", "fix_clean_sc") if f"{k}_dkT" in store}
        cand = {"fix_clean-fix": ("fix_clean", fx), "fix_clean-source": ("fix_clean", src_t),
                "fix_sc-fix": ("fix_sc", fx), "fix_sc-control_sc": ("fix_sc", "control_sc"), "fix_sc-source": ("fix_sc", src_t),
                "fix_clean_sc-fix": ("fix_clean_sc", fx), "fix_clean_sc-control_sc": ("fix_clean_sc", "control_sc"),
                "fix_clean_sc-source": ("fix_clean_sc", src_t), "control_sc-source": ("control_sc", src_t)}
        for k, (a, b) in cand.items():
            if a in V and (not isinstance(b, str) or b in V):
                pairs[k] = (V[a], V[b] if isinstance(b, str) else b)
    deltas.update({k: [] for k in pairs if k not in deltas})
    for _ in range(2000):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for k, (x, y) in pairs.items():
            deltas[k].append(ap(x[1], x[3], x[4], w) - ap(y[1], y[3], y[4], w))
    summ = {"all_dhaka_source_ca_map50": round(all_dk, 2), "n_T_tiles": n}
    for k, (x, y) in pairs.items():
        d = ap(x[1], x[3], x[4]) - ap(y[1], y[3], y[4])
        lo, hi = np.percentile(deltas[k], [2.5, 97.5])
        summ[k] = {"delta": round(d, 2), "ci95": [round(lo, 2), round(hi, 2)]}
    d = summ["fix-control"]
    summ["verdict"] = "GO" if d["delta"] >= 3 and d["ci95"][0] > 0 else "PARK"
    summ["plan"] = plan
    json.dump(summ, open(f"{WORK}/summary.json", "w"), indent=1)
    say("summary", json.dumps(summ))
    pl = json.load(open(f"{WORK}/pseudo.json"))
    L = ["# Kiln UP->Dhaka results (YOLO11n-OBB, CPU)", "",
         f"Verdict (rules.md): {summ['verdict']}", "",
         f"Schedule: {plan['src']} source epochs, {plan['ft']} fine-tune epochs (control and fix); one epoch = {plan['epoch_h']:.2f} h; reduced = {plan['reduced']}.",
         f"Target test T: {n} tiles. All-Dhaka source-only CA mAP50: {summ['all_dhaka_source_ca_map50']} (paper YOLOv11L-OBB: 51.49; UP in-region 79.49).", "",
         "| comparison on T | delta (CA mAP50) | 95% bootstrap CI |", "| --- | --- | --- |"]
    L += [f"| {k} | {summ[k]['delta']} | [{summ[k]['ci95'][0]}, {summ[k]['ci95'][1]}] |" for k in pairs]
    L += ["", "| arm | tiles | gt | CA mAP50 | CFCBK | FCBK | Zigzag |", "| --- | --- | --- | --- | --- | --- | --- |"]
    L += [f"| {r['arm']} | {r['tiles']} | {r['gt']} | {r['ca_map50']} | {r['ap50_CFCBK']} | {r['ap50_FCBK']} | {r['ap50_Zigzag']} |" for r in rows]
    st = pl["pseudo"]
    L += ["", f"Pseudo-labels: tau {pl['tau']}, {st['boxes']} boxes on {st['tiles_pos']} tiles, {st['tiles_neg']} negative tiles, {st['tiles_dropped']} dropped; "
          f"precision against hidden A labels {st['boxes_tp_hidden'] / max(st['boxes'], 1):.3f}.",
          "One seed; best.pt chosen by Ultralytics default fitness on UP val for every arm."]
    open(f"{WORK}/results.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
