# rules.md "Fifth region: Khulna confirmation": YOLO11m, seeds 0-2, source/control_sc/fix_sc/control_sc_es, then 3-seed ensemble.
import glob, os, shutil, subprocess, sys

def run(cmd):
    subprocess.run(cmd, shell=True, check=True)

run(f"{sys.executable} -m pip install -q ultralytics==8.4.215 shapely pyarrow huggingface_hub")
SC = os.path.dirname(glob.glob("/kaggle/input/**/ensemble_dirs.py", recursive=True)[0])
T, OUT = "/kaggle/tmp", "/kaggle/working"
os.makedirs(T, exist_ok=True)
from huggingface_hub import snapshot_download
snapshot_download("SustainabilityLabIITGN/SentinelKilnDB", repo_type="dataset", local_dir=f"{T}/hf")
run(f"curl -sSfL -o {T}/ne.geojson https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_1_states_provinces.geojson")
run(f"{sys.executable} -I {SC}/prep.py {T}/hf {T}/ne.geojson {T}/yolo")
assert sum(1 for _ in open(f"{T}/yolo/tiles.csv")) == 26559, "UP/Dhaka tile count differs from the Mac runs"
run(f"TARGET=Bangladesh:Khulna ONLY_TARGET=1 {sys.executable} -I {SC}/prep.py {T}/hf {T}/ne.geojson {T}/yolo_khu")
for s in ("up_train", "up_val", "up_test"):
    os.symlink(f"{T}/yolo/{s}", f"{T}/yolo_khu/{s}")
print("khulna A/T tiles", len(os.listdir(f"{T}/yolo_khu/dk_A/images")), len(os.listdir(f"{T}/yolo_khu/dk_T/images")), flush=True)
shutil.rmtree(f"{T}/hf")
works = []
for seed in (0, 1, 2):
    work = f"{T}/m_khu_s{seed}"; os.makedirs(work, exist_ok=True); works.append(work)
    env = dict(os.environ, KILN_DEVICE="0", KILN_MODEL="yolo11m-obb.pt", KILN_SEED=str(seed), KILN_THREADS="4", YOLO_CONFIG_DIR=f"{T}/cfg")
    rc = subprocess.run([sys.executable, f"{SC}/size_run.py", f"{T}/yolo_khu", work], env=env).returncode
    if rc == 0:
        rc = subprocess.run([sys.executable, f"{SC}/ctl_es.py", f"{T}/yolo_khu", work], env=env).returncode
    dst = f"{OUT}/m_khu_s{seed}"; os.makedirs(dst, exist_ok=True)
    for f in glob.glob(f"{work}/*.json") + glob.glob(f"{work}/eval_*.npz") + glob.glob(f"{work}/progress.log"):
        shutil.copy(f, dst)
    if os.path.exists(f"{work}/runs/source/weights/best.pt"):
        shutil.copy(f"{work}/runs/source/weights/best.pt", f"{dst}/source_best.pt")
    print(work, "rc", rc, flush=True)
env = dict(os.environ, KILN_DEVICE="0", YOLO_CONFIG_DIR=f"{T}/cfg")
subprocess.run([sys.executable, f"{SC}/ensemble_dirs.py", f"{T}/yolo_khu", f"{OUT}/m_khu_ensemble.json"] + works, env=env)
