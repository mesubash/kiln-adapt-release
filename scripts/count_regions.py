"""Count SentinelKilnDB tiles (and labelled tiles) per Natural Earth admin-1 region, for the third-region rule.

Usage: count_regions.py <hf_dir> <ne_admin1.geojson>
"""
import collections, json, sys
import pyarrow.parquet as pq
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

hf, ne = sys.argv[1:3]
feats = [f for f in json.load(open(ne))["features"] if f["properties"]["admin"] in ("India", "Bangladesh", "Pakistan", "Afghanistan", "Nepal")]
geoms = [shape(f["geometry"]) for f in feats]
tree = STRtree(geoms)
n, lab = collections.Counter(), collections.Counter()
for split in ("train", "val", "test"):
    pf = pq.ParquetFile(f"{hf}/{split}/{split}.parquet")
    for g in range(pf.num_row_groups):
        for r in pf.read_row_group(g, columns=["image_name", "yolo_obb_label"]).to_pylist():
            lat, lon = map(float, r["image_name"][:-4].split("_"))
            pt = Point(lon, lat)
            hit = [i for i in tree.query(pt) if geoms[i].contains(pt)]
            key = (feats[hit[0]]["properties"]["admin"], feats[hit[0]]["properties"]["name"]) if hit else ("none", "none")
            n[key] += 1
            lab[key] += bool(r["yolo_obb_label"])
for k, v in n.most_common():
    print(f"{v:6d} tiles {lab[k]:6d} labelled  {k[0]} / {k[1]}")
