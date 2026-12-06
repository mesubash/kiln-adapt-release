"""Split the Nepal demo by country (geoBoundaries NPL ADM0): detections, the 40 checked points, SentinelKilnDB tiles.
Usage: python scripts/nepal_border.py"""
import csv, glob, json, math, os
from shapely.geometry import Point, shape
K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPL = shape(json.load(open(f"{K}/data/borders/npl_adm0.geojson"))["features"][0]["geometry"])
inside = lambda lat, lon: NPL.contains(Point(lon, lat))

def latlon(tile, poly):  # detection box centre: tile name is the chip centre; 10 m pixels, 128 px chips
    la, lo = map(float, tile.split("_"))
    cx, cy = sum(q[0] for q in poly) / 4, sum(q[1] for q in poly) / 4
    return la - (cy - 64) * 10 / 111320, lo + (cx - 64) * 10 / (111320 * math.cos(math.radians(la)))

chips = [os.path.basename(f)[:-4] for f in glob.glob(f"{K}/data/nepal/images/*.png")]
n_chip_np = sum(inside(*map(float, c.split("_"))) for c in chips)
print(f"demo chips: {len(chips)}, in Nepal {n_chip_np}, outside {len(chips) - n_chip_np}")
det = json.load(open(f"{K}/work_nepal/nepal_detections.json"))["detections"]
pts = [latlon(t, p) for t, v in det.items() for s, p in v]
n_np = sum(inside(a, b) for a, b in pts)
print(f"adapted detections: {len(pts)}, in Nepal {n_np}, outside {len(pts) - n_np}")
rows = list(csv.DictReader(open(f"{K}/research/nepal_check_40.csv")))
print("40-point sample outside Nepal:", [r["n"] for r in rows if not inside(float(r["lat"]), float(r["lon"]))])
sk = [os.path.basename(f)[:-4] for f in glob.glob(f"{K}/data/skdb_nepal/images/*.png")]
sk_np = [t for t in sk if inside(*map(float, t.split("_")))]
lab = lambda t: sum(1 for l in open(f"{K}/data/skdb_nepal/labels/{t}.txt") if l.strip())
print(f"SentinelKilnDB tiles in demo bbox: {len(sk)}, in Nepal {len(sk_np)}, with kilns {sum(lab(t) > 0 for t in sk_np)}, kilns {sum(lab(t) for t in sk_np)}")
