# YOLO11s with the adopted class-agnostic variants (rules.md "Class-agnostic and clean-tile pseudo-labels"): seeds 0-2, Dhaka then Punjab.
import glob, json, os, shutil, subprocess, sys

def run(cmd):
    subprocess.run(cmd, shell=True, check=True)

run(f"{sys.executable} -m pip install -q ultralytics==8.4.215 shapely pyarrow huggingface_hub")
SC = os.path.dirname(glob.glob("/kaggle/input/**/pipeline.py", recursive=True)[0])
T, OUT = "/kaggle/tmp", "/kaggle/working"
os.makedirs(T, exist_ok=True)
from huggingface_hub import snapshot_download
snapshot_download("SustainabilityLabIITGN/SentinelKilnDB", repo_type="dataset", local_dir=f"{T}/hf")
run(f"curl -sSfL -o {T}/ne.geojson https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_1_states_provinces.geojson")
run(f"{sys.executable} -I {SC}/prep.py {T}/hf {T}/ne.geojson {T}/yolo")
assert sum(1 for _ in open(f"{T}/yolo/tiles.csv")) == 26559, "Dhaka tile count differs from the Mac runs"
run(f"TARGET=Pakistan:Punjab ONLY_TARGET=1 {sys.executable} -I {SC}/prep.py {T}/hf {T}/ne.geojson {T}/yolo_pb")
for s in ("up_train", "up_val", "up_test"):
    os.symlink(f"{T}/yolo/{s}", f"{T}/yolo_pb/{s}")
print("punjab tiles.csv lines", sum(1 for _ in open(f"{T}/yolo_pb/tiles.csv")), flush=True)
shutil.rmtree(f"{T}/hf")
KEEP = ["summary.json", "results.md", "metrics.csv", "pseudo.json", "progress.log"]

def go(data, work, seed):
    os.makedirs(work, exist_ok=True)
    json.dump({"epoch_h": 0.0, "src": 40, "ft": 15, "reduced": False}, open(f"{work}/plan.json", "w"))
    env = dict(os.environ, KILN_DEVICE="0", KILN_MODEL="yolo11s-obb.pt", KILN_SEED=str(seed), KILN_THREADS="4", YOLO_CONFIG_DIR=f"{T}/cfg", KILN_VARIANTS="clean,sc", KILN_ARMS="control_sc,fix_sc,fix_clean_sc")
    rc = subprocess.run([sys.executable, f"{SC}/pipeline.py", data, work], env=env).returncode
    dst = f"{OUT}/{os.path.basename(work)}"
    os.makedirs(dst, exist_ok=True)
    for f in KEEP + [os.path.basename(p) for p in glob.glob(f"{work}/eval_*.npz")]:
        if os.path.exists(f"{work}/{f}"):
            shutil.copy(f"{work}/{f}", dst)
    print(os.path.basename(work), "rc", rc, open(f"{work}/summary.json").read() if os.path.exists(f"{work}/summary.json") else "", flush=True)

for s in (0, 1, 2):
    dk = f"{T}/s_dk_s{s}"
    go(f"{T}/yolo", dk, s)
    pb = f"{T}/s_pb_s{s}"
    os.makedirs(f"{pb}/runs", exist_ok=True)
    for a in ("source", "control", "control_sc"):  # UP-only arms are shared between regions
        shutil.copytree(f"{dk}/runs/{a}", f"{pb}/runs/{a}")
    go(f"{T}/yolo_pb", pb, s)
