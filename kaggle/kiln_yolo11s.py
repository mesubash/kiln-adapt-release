# Larger-model check (rules.md, "Larger model"): YOLO11s-OBB, UP -> Dhaka, seed 0, same protocol as the nano runs.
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
n = sum(1 for _ in open(f"{T}/yolo/tiles.csv"))
print("tiles.csv lines", n, flush=True)
assert n == 26559, "tile count differs from the Mac runs; stop (rules.md)"
shutil.rmtree(f"{T}/hf")
W = f"{T}/work_s"
os.makedirs(W, exist_ok=True)
json.dump({"epoch_h": 0.0, "src": 40, "ft": 15, "reduced": False}, open(f"{W}/plan.json", "w"))
env = dict(os.environ, KILN_DEVICE="0", KILN_MODEL="yolo11s-obb.pt", KILN_SEED="0", KILN_THREADS="4", YOLO_CONFIG_DIR=f"{T}/cfg")
rc = subprocess.run([sys.executable, f"{SC}/pipeline.py", f"{T}/yolo", W], env=env).returncode
for f in ["summary.json", "results.md", "metrics.csv", "pseudo.json", "progress.log", "plan.json"] + [os.path.basename(p) for p in glob.glob(f"{W}/eval_*.npz")]:
    if os.path.exists(f"{W}/{f}"):
        shutil.copy(f"{W}/{f}", OUT)
sys.exit(rc)
