"""Split SentinelKilnDB tiles into UP (source) and Dhaka (target) YOLO-OBB folders.

Usage: python -I prep.py <hf_dir> <ne_admin1.geojson> <out_dir>
Region from the lat_lon in the file name, point-in-polygon on Natural Earth admin-1.
"""
import csv, json, os, random, sys
import pyarrow.parquet as pq
from shapely.geometry import Point, shape
from shapely.prepared import prep

hf, ne, out = sys.argv[1:4]
T_ADMIN, T_NAME = os.environ.get("TARGET", "Bangladesh:Dhaka").split(":")
ONLY_TARGET = os.environ.get("ONLY_TARGET") == "1"
polys = {}
for f in json.load(open(ne))["features"]:
    p = f["properties"]
    if (p["admin"], p["name"]) in {("India", "Uttar Pradesh"), (T_ADMIN, T_NAME)}:
        polys["up" if (p["admin"], p["name"]) == ("India", "Uttar Pradesh") else "dk"] = prep(shape(f["geometry"]))
assert set(polys) == {"up", "dk"}

rng = random.Random(0)
rows = []  # (name, region)
for split in ("train", "val", "test"):
    pf = pq.ParquetFile(f"{hf}/{split}/{split}.parquet")
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["image_name", "image", "yolo_obb_label"]).to_pylist()
        for r in t:
            lat, lon = map(float, r["image_name"][:-4].split("_"))
            reg = next((k for k, pg in polys.items() if pg.contains(Point(lon, lat))), None)
            if reg is None:
                continue
            if reg == "up" and ONLY_TARGET:
                continue
            if reg == "up":
                u = rng.random()
                sub = "up_train" if u < 0.6 else "up_val" if u < 0.8 else "up_test"
            else:
                sub = "dk"  # assigned to A/T by grid cell below
            d = f"{out}/{sub}"
            os.makedirs(f"{d}/images", exist_ok=True)
            os.makedirs(f"{d}/labels", exist_ok=True)
            stem = r["image_name"][:-4]
            with open(f"{d}/images/{stem}.png", "wb") as fh:
                fh.write(r["image"])
            with open(f"{d}/labels/{stem}.txt", "w") as fh:
                fh.write("".join(l.strip() + "\n" for l in r["yolo_obb_label"]))
            rows.append((stem, sub, lat, lon, len(r["yolo_obb_label"]), split))

# Dhaka: half of the 0.1 degree cells to A (adaptation), half to T (test)
cells = sorted({(int(lat // 0.1), int(lon // 0.1)) for _, s, lat, lon, _, _ in rows if s == "dk"})
random.Random(0).shuffle(cells)
a_cells = set(cells[: len(cells) // 2])
for sub in ("dk_A", "dk_T"):
    for k in ("images", "labels"):
        os.makedirs(f"{out}/{sub}/{k}", exist_ok=True)
final = []
for stem, s, lat, lon, n, split in rows:
    if s == "dk":
        s = "dk_A" if (int(lat // 0.1), int(lon // 0.1)) in a_cells else "dk_T"
        for k, ext in (("images", "png"), ("labels", "txt")):
            os.rename(f"{out}/dk/{k}/{stem}.{ext}", f"{out}/{s}/{k}/{stem}.{ext}")
    final.append((stem, s, lat, lon, n, split))
with open(f"{out}/tiles.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["tile", "subset", "lat", "lon", "n_boxes", "hf_split"])
    w.writerows(final)
from collections import Counter
c, b = Counter(), Counter()
for _, s, _, _, n, _ in final:
    c[s] += 1; b[s] += n
for s in sorted(c):
    print(s, "tiles", c[s], "boxes", b[s])
