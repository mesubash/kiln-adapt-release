"""Nepal Terai demo, imagery step (rules.md "Nepal Terai demonstration"): fit a per-band linear map from Sentinel-2 L2A
to SentinelKilnDB tile values on Dhaka, then cut Bara/Parsa into 128x128 chips with that frozen map.

Usage: nepal_tiles.py <out_dir>   (needs network: Element84 earth-search STAC, public AWS COGs)
"""
import json, os, sys
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

out = sys.argv[1]
os.makedirs(f"{out}/images", exist_ok=True)
API = "https://earth-search.aws.element84.com/v1"
BANDS = ("red", "green", "blue")
TARGET = {"red": (8, 46, 155), "green": (12, 64, 163), "blue": (10, 51, 157)}  # SentinelKilnDB Dhaka tiles, p2/p50/p98
DHAKA = [89.35, 22.95, 91.11, 25.33]
NEPAL = [84.65, 26.85, 85.35, 27.35]
cat = Client.open(API)


def scenes(bbox, when, n):
    items = cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=when, query={"eo:cloud_cover": {"lt": 3}}).item_collection()
    return sorted(items, key=lambda i: i.properties["eo:cloud_cover"])[:n]


# 1. fit the map on Dhaka (downsampled reads are enough for percentiles)
vals = {b: [] for b in BANDS}
for it in scenes(DHAKA, "2024-01-01/2024-03-31", 6):
    for b in BANDS:
        with rasterio.open(it.assets[b].href) as src:
            a = src.read(1, out_shape=(src.height // 8, src.width // 8), resampling=Resampling.average).astype(float)
            vals[b].append(a[a > 0].ravel())
coef = {}
for b in BANDS:
    v = np.concatenate(vals[b])
    p = np.percentile(v, (2, 50, 98))
    A = np.vstack([p, np.ones(3)]).T
    coef[b] = np.linalg.lstsq(A, np.array(TARGET[b], float), rcond=None)[0].tolist()
    print(b, "L2A p2/p50/p98", p.round(1).tolist(), "-> map", [round(c, 5) for c in coef[b]], flush=True)
json.dump(coef, open(f"{out}/radiometric_map.json", "w"), indent=1)

# 2. Nepal chips, one least-cloudy scene per MGRS tile
seen, n = set(), 0
for it in scenes(NEPAL, "2025-01-01/2025-03-31", 20):
    tile = it.properties.get("s2:mgrs_tile") or it.id.split("_")[1]
    if tile in seen:
        continue
    seen.add(tile)
    with rasterio.open(it.assets["red"].href) as src:
        tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        x0, y0 = tf.transform(NEPAL[0], NEPAL[1]); x1, y1 = tf.transform(NEPAL[2], NEPAL[3])
        win = from_bounds(max(x0, src.bounds.left), max(y0, src.bounds.bottom), min(x1, src.bounds.right), min(y1, src.bounds.top), src.transform).round_offsets().round_lengths()
        if win.width < 128 or win.height < 128:
            continue
        wt, crs = src.window_transform(win), src.crs
    rgb = []
    for b in BANDS:
        with rasterio.open(it.assets[b].href) as src:
            a = src.read(1, window=win).astype(float)
        m, c = coef[b]
        rgb.append(np.clip(a * m + c, 0, 255))
    rgb = np.stack(rgb, -1).astype(np.uint8)
    back = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    for r in range(0, rgb.shape[0] - 127, 128):
        for c in range(0, rgb.shape[1] - 127, 128):
            chip = rgb[r:r + 128, c:c + 128]
            if (chip.sum(-1) == 0).mean() > 0.05:
                continue
            x, y = wt * (c + 64, r + 64)
            lon, lat = back.transform(x, y)
            name = f"{lat:.4f}_{lon:.4f}"
            if name in seen:
                continue
            Image.fromarray(chip).save(f"{out}/images/{name}.png"); n += 1
    print("scene", it.id, "cloud", it.properties["eo:cloud_cover"], "chips so far", n, flush=True)
print("chips", n)
