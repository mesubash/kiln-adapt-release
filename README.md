# Label-free brick-kiln detector adaptation across borders

Code for the paper *Adapting Brick Kiln Detectors Across South Asian Borders Without Target Labels* (SentinelKilnDB, Sentinel-2).

A detector trained on Uttar Pradesh (India) is adapted to Bangladesh and Pakistan without target labels: confident source-model detections on unlabelled target tiles, a kiln-shape prior, and class-agnostic fine-tuning on source plus pseudo-labelled tiles.

## Contents

| Path | What it is |
|---|---|
| `scripts/prep.py` | Builds the source (UP) and target folders from SentinelKilnDB, assigning tiles to regions with Natural Earth admin-1 polygons and splitting each target into adaptation (A) and test (T) tiles on a 0.1° grid |
| `scripts/pipeline.py` | Training, pseudo-labelling, evaluation (class-agnostic rotated mAP50) and the shared helpers |
| `scripts/size_run.py` | One region and seed: source, source-only control, adapted model |
| `scripts/ctl_es.py`, `ctl_im.py` | Exact-step and iteration-matched source-only controls |
| `scripts/cell_bootstrap.py`, `hier_bootstrap.py`, `c3_bootstrap.py` | Grid-cell and hierarchical bootstrap intervals |
| `scripts/tent.py`, `mean_teacher.py` | Tent and mean-teacher baselines |
| `kaggle/` | The Kaggle GPU notebooks (YOLO11m/s runs, Rajshahi and Khulna, ConfMix) |
| `rules.md` | Every decision rule, written before the run it governs |
| `results.md` | Every result, including negative ones |

## Reproduce one run

```bash
pip install -r requirements.txt huggingface_hub pyarrow
huggingface-cli download SustainabilityLabIITGN/SentinelKilnDB --repo-type dataset --local-dir hf
curl -sSfLo ne.geojson https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_1_states_provinces.geojson
python -I scripts/prep.py hf ne.geojson data/yolo                 # UP -> Dhaka
mkdir -p work_s0
KILN_SEED=0 KILN_DEVICE=0 python scripts/size_run.py data/yolo work_s0
KILN_SEED=0 KILN_DEVICE=0 python scripts/ctl_es.py data/yolo work_s0
```

Other targets: `TARGET=Pakistan:Punjab ONLY_TARGET=1` (or `Bangladesh:Chittagong`, `Bangladesh:Rajshahi`, `Bangladesh:Khulna`) before `prep.py`. `KILN_DEVICE=mps` runs on Apple silicon.

## Data

SentinelKilnDB is not redistributed here; it is downloaded from its Hugging Face page under its own licence. Please cite it alongside this work.

## Licence

MIT (code). See `LICENSE`.
