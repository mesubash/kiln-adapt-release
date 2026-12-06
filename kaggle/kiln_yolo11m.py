# Model-size check (rules.md I1 amendment): YOLO11m-OBB, seed 0, Dhaka then Punjab; arms source, control_sc, fix_sc.
import glob, os, shutil, subprocess, sys

def run(cmd):
    subprocess.run(cmd, shell=True, check=True)

run(f"{sys.executable} -m pip install -q ultralytics==8.4.215 shapely pyarrow huggingface_hub")
SC = os.path.dirname(glob.glob("/kaggle/input/**/size_run.py", recursive=True)[0])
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
shutil.rmtree(f"{T}/hf")
env = dict(os.environ, KILN_DEVICE="0", KILN_MODEL="yolo11m-obb.pt", KILN_SEED="0", KILN_THREADS="4", YOLO_CONFIG_DIR=f"{T}/cfg")
for data, name in ((f"{T}/yolo", "m_dk_s0"), (f"{T}/yolo_pb", "m_pb_s0")):
    work = f"{T}/{name}"
    os.makedirs(work, exist_ok=True)
    if name == "m_pb_s0":  # UP-only arms are shared between regions
        os.makedirs(f"{work}/runs", exist_ok=True)
        for a in ("source", "control_sc"):
            shutil.copytree(f"{T}/m_dk_s0/runs/{a}", f"{work}/runs/{a}")
    rc = subprocess.run([sys.executable, f"{SC}/size_run.py", data, work], env=env).returncode
    dst = f"{OUT}/{name}"; os.makedirs(dst, exist_ok=True)
    for f in glob.glob(f"{work}/*.json") + glob.glob(f"{work}/eval_*.npz") + glob.glob(f"{work}/progress.log"):
        shutil.copy(f, dst)
    print(name, "rc", rc, flush=True)
