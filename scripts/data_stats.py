"""Tile/kiln counts and kiln-type mix per split (paper data table). Usage: python scripts/data_stats.py"""
import glob, os
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {0: "CFCBK", 1: "FCBK", 2: "Zigzag"}  # class ids as in data.yaml
SPLITS = [("UP train", "yolo/up_train"), ("UP val", "yolo/up_val"), ("UP test", "yolo/up_test"),
          ("Dhaka A", "yolo/dk_A"), ("Dhaka T", "yolo/dk_T"), ("Punjab A", "yolo_pb/dk_A"), ("Punjab T", "yolo_pb/dk_T"),
          ("Chittagong A", "yolo_ctg/dk_A"), ("Chittagong T", "yolo_ctg/dk_T")]
for name, d in SPLITS:
    imgs = glob.glob(f"{K}/data/{d}/images/*.png")
    c = {k: 0 for k in NAMES}
    for f in glob.glob(f"{K}/data/{d}/labels/*.txt"):
        for line in open(f):
            if line.strip():
                c[int(line.split()[0])] += 1
    n = sum(c.values())
    mix = " ".join(f"{NAMES[k]} {100 * v / n:.0f}%" for k, v in c.items()) if n else "-"
    print(f"{name:13s} tiles {len(imgs):6d} kilns {n:6d}  {mix}")
