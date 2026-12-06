# SentinelKilnDB UP → Dhaka: no-label adaptation test (rules fixed 2026-11-18, before any data)

Question: does a kiln-specific pseudo-label adaptation, using unlabelled Dhaka tiles only, raise class-agnostic mAP50 on held-out Dhaka tiles by at least 3 points over a source-only model trained on Uttar Pradesh?

## Step A (reproduce)

The paper reports T2 only for L-size models (Table 4a, CA mAP50 UP/Dhaka: YOLOv11L-OBB 79.49 / 51.49). No nano or small row exists, so Step A cannot be a reproduction for our model. Our own source-only YOLO11n-OBB is the comparison. Its UP in-region test and all-Dhaka numbers are reported next to 79.49 / 51.49 as context only.

## Data and split

- HF SustainabilityLabIITGN/SentinelKilnDB, all three Parquet splits pooled. Licence recorded from the card. Read with `python -I`.
- Region of a tile: the `lat,lon` in its file name, point-in-polygon against Natural Earth 10m admin-1 polygons ("Uttar Pradesh", India; "Dhaka", Bangladesh). If the Natural Earth Dhaka polygon still includes Mymensingh, use it as is and record that.
- Source = UP tiles, random 60:20:20 train/val/test (seed 0), as in the paper.
- Target = Dhaka tiles, split by 0.1° grid cells, half the cells at random (seed 0) to A (adaptation, images only, labels never read during training) and half to T (test). Cell split keeps overlapping tiles on one side.

## Model and budget (CPU, 32 threads)

- YOLO11n-OBB (Ultralytics, DOTA-pretrained weights), imgsz 128, batch 64, default augmentation, SGD defaults, seed 0.
- Planned: 40 source epochs, 15 fine-tune epochs. A timing run of 1 epoch decides: if 40+15+15 epochs (source, fix fine-tune, control fine-tune) would exceed about 8 h, cut to 20/8/8 and record it. If even that cannot finish, verdict NEEDS-GPU.

## Arms

1. Source-only: trained on UP train, best epoch by UP val mAP50.
2. Control: source-only weights fine-tuned for the same fine-tune epochs on UP train only (same compute as the fix). This is the baseline for the verdict.
3. Fix (primary, pre-registered): pseudo-label self-training, one round.
   - Run the source-only model on A tiles.
   - Keep a box if score ≥ τ, where τ is the lowest threshold whose class-agnostic precision (IoU ≥ 0.5) on UP val is ≥ 0.90.
   - Kiln geometry prior: keep a box only if its long side, short side and long/short ratio fall inside the 1st–99th percentile of UP train boxes.
   - Tile handling: tiles with kept boxes get them as labels (predicted class); tiles whose max score < 0.10 become negatives; all other A tiles are dropped (uncertain).
   - Fine-tune the source-only weights on UP train + pseudo-labelled A tiles, same epochs as the control.
4. AdaBN (secondary, reported only): source-only weights with BatchNorm running statistics re-estimated on A images.

No hyperparameter is chosen on Dhaka labels. Temporal-consistency filtering across Sentinel-2 dates is not used: the release has one image per location (Nov 2023 – Feb 2024 window), and fetching extra dates is out of scope for this test.

## Metric

- Class-agnostic mAP50 on T: predictions at conf 0.05, NMS IoU 0.5, max 300 per tile (the repo's eval settings); greedy matching by score with rotated-polygon IoU ≥ 0.5; COCO 101-point interpolated AP.
- 95% CI: 2,000 paired bootstrap resamples of T tiles (seed 0), percentile interval of Δ = mAP(fix) − mAP(control).
- Also reported: source-only on T and on all Dhaka, UP test, AdaBN on T, per-class AP50 on T, pseudo-label count and precision against the hidden A labels (diagnostic only, computed after training).

## Decision

- PASS (GO) if Δ ≥ 3.0 points and the CI lower bound > 0.
- Otherwise PARK. NEEDS-GPU if the reduced schedule cannot finish.
- One seed only because of CPU budget; stated as a limitation. Extra seeds only if time remains, reported but not used for the verdict.

## Addendum (2026-11-18, after the region split, before any model was scored)

The server is shared and was at load average ~196 on 64 cores when training started (our process got about 4 cores at nice 10); the first iterations ran at ~16 s per batch of 64. A third, minimal tier is added: 10 source + 4 + 4 fine-tune epochs, allowed up to 24 h. Tier choice: the first of 40/15/15, 20/8/8 (both ≤ 8 h) or 10/4/4 (≤ 24 h) whose projected time, plus 15% for evaluation, fits. If none fits, the verdict is NEEDS-GPU. Region split counts: UP train/val/test 14,687 / 4,891 / 4,890 tiles; Dhaka A 976 tiles (1,360 boxes), T 1,114 tiles (1,513 boxes). The Natural Earth Dhaka polygon is the pre-2015 division and includes Mymensingh.

## Addendum 2 (2026-11-19, before any model was scored)

Server run stopped at NEEDS-GPU (1.30 h per epoch). Same data split (copied from the server), same code and settings, rerun on the Mac GPU (device mps, `KILN_DEVICE=mps`). Timing epoch 0.032 h, so the planned 40/15/15 tier applies. No other change.

## Robustness check (rules fixed 2026-11-19, after the seed-0 GO, before seeds 1-2 were run)
Same data split, code and 40/15/15 schedule; only the training seed changes (Ultralytics seed 1 and 2; the source model is retrained per seed). Bootstrap seed stays 0.
- GO confirmed if the mean of the three fix-minus-control deltas (seeds 0, 1, 2) is >= 3.0 points and every seed's delta is > 0.
- Otherwise: downgrade to "promising, not robust" and do not invest further before a new idea.
Second region (Punjab, Pakistan) comes after, with the same rule per region.

## Second region: Punjab, Pakistan (rules fixed 2026-11-19, before any Punjab tile was seen)
- Target = tiles inside the Natural Earth 10m admin-1 polygon ("Pakistan", "Punjab"); same 0.1-degree cell split, seed 0, half A (adaptation, images only) and half T (test). Same prep code (TARGET=Pakistan:Punjab).
- Reuse, per seed 0/1/2, the existing source and control weights (both trained on UP only, so they do not depend on the target). Only the pseudo-labelling on Punjab A and the fix fine-tune (15 epochs, same settings) are new. tau and the geometry prior come from UP val/train as before.
- Metric, bootstrap and per-seed CI as for Dhaka, on Punjab T.
- Punjab PASS if the mean fix-minus-control over the three seeds >= 3.0 points and every seed's delta > 0. Also reported: fix-minus-source per seed.
- Paper-level reading: Dhaka PASS + Punjab PASS = strong workshop paper; Punjab FAIL = report as Dhaka-only, do not invest more before a new adaptation idea.

## Larger model (rules fixed 2026-11-20, before any YOLO11s run)

Question: does the gain hold beyond the nano model? Same data, split, τ rule, geometry prior, epochs (40/15/15), imgsz 128, batch 64, metric and bootstrap as the Dhaka seed-0 run; only the starting weights change to YOLO11s-OBB (DOTA-pretrained, Ultralytics 8.4.215). Kaggle T4 (CUDA), seed 0, Dhaka target. Tiles are re-cut on Kaggle with the same `prep.py` from the HF dataset; the tile count must match `data/yolo/tiles.csv` (else stop and report).
PASS: fix − control ≥ 3 mAP50 with 95% CI > 0. FAIL is reported as a limit ("gain shrinks with model size"), not hidden.

## Larger model, generality (rules fixed 2026-11-20, after the YOLO11s Dhaka seed-0 result, before any of these runs)

YOLO11s-OBB, same protocol, Kaggle T4. Seeds 0, 1, 2 on Dhaka (seed 0 is re-run from scratch in the same kernel, which also shows run-to-run noise on CUDA) and on Punjab (Punjab reuses each seed's UP-only source/control weights, as in the nano Punjab runs).
Reported per region: fix − control and fix − source, mean over seeds, with per-seed 95% CIs.
Rule (same as the nano robustness rule): PASS if mean fix − control ≥ 3 and every seed > 0. Separately, **"beats source"** is claimed only if mean fix − source ≥ 2 with every seed's CI lower bound > 0; otherwise the paper states the small-model result as "matches the source model, avoids the control's loss".

## Iterative pseudo-labelling (rules fixed 2026-11-20, before any round-2 run)

Why: with a strong source model the one-round fix adds little over the source (YOLO11s +0.8; nano Dhaka seed 2 +0.3). Round 2 takes labels from the adapted model, which may find kilns the source model missed.
- Round r ≥ 2: τ_r re-picked with the same rule (precision ≥ 0.90) on UP val using the round r−1 fix model; same shape prior; pseudo-labels on A from the round r−1 fix model; fine-tune **from the source weights** (not from the previous fix, to limit confirmation drift) on UP train + round-r labels, same 15 epochs. Env `KILN_ROUNDS` (default 1 = original method).
- First test: 2 rounds on the six existing nano runs (Dhaka and Punjab, seeds 0-2), Mac MPS; round 1 results are reused from cache.
- Rule: round 2 is adopted if mean (fix_r2 − fix) ≥ 1 over the 6 runs with ≥ 5 of 6 positive; report fix_r2 − source and fix_r2 − control for all. If adopted, it is then run on YOLO11s (Kaggle).

## Class-agnostic and clean-tile pseudo-labels (rules fixed 2026-11-20, after the round-2 label analysis, before any of these runs)

Why (findings log 2026-11-20): Dhaka pseudo-labels inherit UP's class prior (FCBK boxes 22% class-correct; Dhaka is 87% Zigzag), and ~42% of hidden kilns on kept tiles are unlabelled.
Arms, all fine-tuned from the same source weights for 15 epochs, same τ and shape prior (`KILN_VARIANTS=clean,sc`):
- `fix_clean`: clean-tile rule: a pseudo-positive tile is dropped if any detection with 0.10 ≤ score < τ is not covered (IoU ≥ 0.5) by a kept box.
- `fix_sc`: original pseudo-labels, fine-tuned with Ultralytics `single_cls=True` (class-agnostic training; the metric is class-agnostic).
- `fix_clean_sc`: both.
- `control_sc`: UP-only fine-tune with `single_cls=True` (matched baseline for the sc arms).
Runs: the six nano runs (Dhaka, Punjab × seeds 0-2), reusing cached source/control/fix.
Rule for each variant X: adopted if mean over 6 runs of (X − source) exceeds mean (fix − source) by ≥ 1.5 mAP50 and X beats fix in ≥ 5 of 6 runs. All four arms and all deltas are reported whatever the outcome. An adopted variant then runs on YOLO11s.

## Two-stage kiln type (analysis, fixed 2026-11-21 16:05, before running)
For each run: boxes and scores from fix_sc (class-agnostic); each box's type = class of the highest-confidence 3-class `fix` prediction overlapping it (rotated IoU ≥ 0.3), else the `source` model's, else FCBK (UP majority). Report per-class AP50 (FCBK, Zigzag) and CA mAP50 for: fix (3-class), two-stage, source, on target T. CPU inference on a server. Analysis only: reported whatever the outcome; it decides whether the paper can claim kiln-type output.

## Third target region (rules fixed 2026-11-21 16:20, before any region count was seen)
Choice rule: among Natural Earth admin-1 regions outside India (other than Dhaka and Punjab, Pakistan) that contain SentinelKilnDB tiles, take the one with the most labelled tiles; ties broken alphabetically. Same split (0.1° grid cells, A/T halves, seed 0), same nano protocol, seeds 0-2, reusing each seed's UP-only source/control/control_sc. Arms: source, control, fix, control_sc, fix_sc (adopted method). Rules: fix − control mean ≥ 3 with every seed > 0 (original rule), and fix_sc − source mean ≥ 3 with every seed's CI > 0 (adopted-method claim).

## Nepal Terai demonstration (procedure fixed 2026-11-21 18:40, before any Nepal image is seen)
Purpose: show the method in the intended use (a new country with no labels). No accuracy claim; Nepal has no labels.
1. Imagery: Sentinel-2 L2A (Element84 earth-search STAC on AWS, open), bands B04/B03/B02 at 10 m, least-cloudy scene(s) Jan-Mar 2025.
2. Radiometric match: per-band linear map from L2A reflectance to SentinelKilnDB tile values, fitted by matching the 2nd/50th/98th percentiles of L2A pixels over the bounding box of SentinelKilnDB Dhaka tiles to the same percentiles of those tiles. Fitted on Dhaka only, then frozen.
3. Area: Bara and Parsa districts (Natural Earth / bounding box lat 26.85-27.35, lon 84.65-85.35), cut into 128x128 chips.
4. Method: nano source model (seed 0) → pseudo-labels on all Nepal chips (τ 0.48 from UP val, shape prior) → class-agnostic fine-tune (15 epochs) → detections at conf 0.25. Report: number of detections, chips with detections, a map, and 20 random detections shown as image crops for visual inspection. Plausibility check against any published Nepal kiln count found for these districts (cited only if read).

## Duplicate-class boxes (analysis, written 2026-11-22 before running)
Question: why does class-agnostic fine-tuning on source data alone (control_sc) raise CA mAP50 (Chittagong +7.7)? Hypothesis: the 3-class source model places two boxes of different classes on one kiln; per-class NMS keeps both, so one is a false positive under the class-agnostic metric.
Test: on the adaptation half A (labels used for analysis only, never for training; test half T untouched), seed 0 of each region, compare CA mAP50 of (a) source with per-class NMS (as evaluated), (b) source with class-agnostic NMS, (c) control_sc.
Rule: if (b) − (a) ≥ 0.5 × ((c) − (a)) on Chittagong, the paper attributes the class-agnostic gain mainly to duplicate removal; otherwise it says duplicates explain only part and the rest is unexplained.

## Component ablations (rules fixed 2026-11-22, before any ablation run; reviewer request)
Arms (all class-agnostic, 15 epochs from the same source weights, same τ, source train + target pseudo tiles; seed 0 in Dhaka, Punjab and Chittagong):
- abl_noshape: no kiln-shape prior (keep every box with score ≥ τ); negatives as in fix_sc.
- abl_noneg: shape prior kept, no target negative tiles (only pseudo-positive tiles added).
- abl_plain: neither (plain one-round class-agnostic self-training: boxes ≥ τ, positive tiles only).
Reported: CA mAP50 on T, delta to fix_sc with grid-cell bootstrap CI. A component is called "useful" if fix_sc − ablation has mean ≥ 1.0 over the three regions and is positive in at least 2 of 3; otherwise the paper says it is not needed (and the recipe may be simplified). All outcomes are reported.

## Nepal 40-point check: labelling rule (fixed 2026-11-22, before the author's labels; replaces the first pass's informal judgement)
A detection is a kiln (yes) if its point lies on a brick-kiln complex (firing ring/trench, chimney, or brick stacks attached to the kiln) or within 75 m of the firing ring (half a kiln length; 1.5× the 50 m Google Maps scale bar). Otherwise no; "near" (75-200 m from a kiln) is noted in a comment but counts as no. Cement-block factories, sheds, pits and bare ground are no. Unsure only when imagery is too poor to decide. Labels by the author (human) are final; the AI first pass is kept for comparison.

## Border-strip validation (fixed 2026-11-22, before comparing)
The Nepal demo bbox includes 393 chips in India (Bihar) where SentinelKilnDB has 192 hand-validated tiles (2023-24 imagery). Within the footprint of those SKDB tiles only (where labels are complete), compare the adapted Nepal-run detections (2025 imagery, score ≥ 0.25) with SKDB kiln centres: a detection is correct if its centre is within 75 m of a labelled kiln centre (same rule as the 40-point check); recall = share of labelled kilns with a detection within 75 m. Report precision and recall overall and for score ≥ 0.6, with Wilson 95% CIs. Caveat stated in the paper: imagery dates differ by about one year (kilns may open or close).
Follow-up (fixed before running): run the Nepal-adapted model and the Dhaka seed-0 source and fix_sc models on the SKDB border-strip tiles themselves (SKDB imagery, CPU) and report CA mAP50 and recall at score ≥ 0.25. If recall on SKDB imagery is at least 3× the recall on our L2A chips, the paper attributes the Nepal recall gap mainly to the imagery pipeline (radiometric mapping), not to the region.
Follow-up 2 (2026-11-22, reviewer request, before running): repeat the SKDB-imagery evaluation on exactly the 111 labelled kilns covered by our chips, with the same 75 m centre rule (score ≥ 0.25), so both pipelines are compared on identical objects.

## Improvement round (rules fixed 2026-11-22, before any of these runs)
Development regions: Dhaka and Punjab (their T halves have been used before; results here are development evidence). Baseline: fix_sc of the same region, seed and model size.
- I1 Larger model: YOLO11m-OBB (DOTA-pretrained), arms source, control_sc, fix_sc, Dhaka + Punjab, seeds 0-2, Kaggle T4, same recipe and epochs. Reported as model scaling. If fix_sc(m) − fix_sc(s) has mean ≥ 1.0 over the 6 runs and ≥ 5/6 positive, the final system uses YOLO11m; otherwise YOLO11s.
- I2 Second class-agnostic round: pseudo-labels from the fix_sc model (τ recalibrated on UP val, same shape prior and tile rules), class-agnostic fine-tune from the source weights, nano, Dhaka + Punjab seeds 0-2 (Mac). Adopt if I2 − fix_sc mean ≥ 1.0 and ≥ 5/6 positive.
- I3 Seed ensemble at inference: union of the three seeds' fix_sc detections per tile, rotated NMS at IoU 0.5 (score = max), nano, Dhaka + Punjab (and reported for Chittagong). Adopt if ensemble − mean single-seed ≥ 1.0 in both development regions.
- Not run in this round (implementation cost; listed as future work): mean-teacher self-training, background-recalibration loss.
Confirmation: the final configuration (adopted components only) is run once, seeds 0-2, on a fourth target region chosen by a rule fixed now: the non-Indian SentinelKilnDB region (Natural Earth admin-1) with the most labelled tiles after Dhaka, Punjab and Chittagong. From research/region_counts.txt that is Bangladesh / Rajshahi (1,299 labelled of 1,353 tiles). Same A/T 0.1° grid split, scored once. Reported whatever the outcome.
Amendment (2026-11-22, before any I1 run): compute budget (YOLO11m ≈ 2.5× YOLO11s; 6 runs ≈ 24 T4-hours) → I1 runs seed 0 only in Dhaka and Punjab, arms source, control_sc, fix_sc only. Size rule becomes: use YOLO11m if fix_sc(m) − fix_sc(s) ≥ 1.0 in both regions; otherwise YOLO11s. Reported as a single-seed scaling check.

## Competitor C1: Tent (rules fixed 2026-11-22, before any run)
Source model; only BatchNorm affine parameters trainable; BN in train mode on target A tiles (batch 64, 1 epoch, shuffled with the seed); loss = mean binary entropy of class scores over the 100 highest-scoring anchors per tile; SGD lr 1e-4, momentum 0.9. Settings fixed a priori (Tent paper defaults scaled for detection), not tuned. Evaluated on T like every arm; Dhaka, Punjab, Chittagong, seeds 0-2 (nano). Reported as a competitor row; no adoption decision.

## Competitor C2: mean-teacher-style iterative self-training (rules fixed 2026-11-22, before any run)
Teacher initialised from the source model; for each of 15 epochs (same budget as fix_sc): the teacher pseudo-labels all target A tiles (score ≥ τ, τ calibrated on UP val as for fix_sc, no shape prior, every tile with a pseudo-box is kept, others dropped), the student trains 1 epoch (Ultralytics default strong augmentation: mosaic, HSV, flips) on source train + current pseudo-labels, class-agnostic; then teacher ← 0.9·teacher + 0.1·student (EMA once per epoch). Final model = teacher. Settings fixed a priori, not tuned. Run on Kaggle T4: Dhaka, Punjab, Chittagong, seeds 0-2 if quota allows, else seed 0. Reported as a competitor row.

## Final configuration and Rajshahi confirmation (fixed 2026-11-23, before any Rajshahi result)
Adopted by the rules above: YOLO11m-OBB; fix_sc recipe unchanged (τ calibrated on UP val, shape prior, target negatives, class-agnostic 15-epoch fine-tune from source); 3-seed ensemble at inference (union + rotated NMS 0.5, score = max). Rejected: second rounds, clean-tile, Tent, AdaBN.
Rajshahi (data/yolo_raj, untouched): seeds 0-2, arms source, control_sc, fix_sc with YOLO11m (Kaggle), plus the same with YOLO11n (Mac) for comparability with the main table; ensemble of the three fix_sc seeds per model size. Scored once. Confirmation claim if the YOLO11m ensemble beats the YOLO11m source mean by ≥ 3 mAP50 with every seed's fix_sc − source grid-cell CI > 0. Reported whatever the outcome.
Amendment (2026-11-23, before any Rajshahi result): Kaggle weekly GPU quota exhausted. The nano Rajshahi arms run first on the Mac (source/control_sc reused from the matching UP-only seed runs, which never saw Rajshahi). The YOLO11m Rajshahi arms run when GPU time is available (Kaggle after the weekly reset, or the Mac overnight if one seed fits); the confirmation claim for the final configuration waits for them.

## Competitor C2: mean-teacher-style iterative self-training (rules fixed 2026-11-23, before any run)
Teacher initialised from the source model; for each of 15 epochs (same budget as fix_sc): the teacher pseudo-labels all target A tiles (score ≥ τ, τ calibrated on UP val as for fix_sc, no shape prior, only tiles with a pseudo-box kept), the student trains 1 epoch (Ultralytics default strong augmentation: mosaic, HSV, flips; no warm-up) on source train + current pseudo-labels, class-agnostic; then teacher ← 0.9·teacher + 0.1·student (EMA once per epoch). Final model = teacher. Settings fixed a priori, not tuned. Nano, Dhaka/Punjab/Chittagong seed 0 (Mac), more seeds if time allows. Reported as a competitor row.

## Competitor C2b: mean teacher with per-epoch threshold recalibration (fixed 2026-11-23 10:25, before any C2b run; motivated by C2's pseudo-box collapse 588→425→168→54 in epochs 0-3 on Chittagong)
Identical to C2 except that before each epoch's pseudo-labelling, τ is recalibrated on UP val for the current teacher (lowest threshold with class-agnostic precision ≥ 0.90), so the teacher's score drift does not starve the student. Same regions/seed. Both C2 and C2b are reported; the paper uses the better of the two as the mean-teacher row and states both.

## Iteration-matched control (fixed 2026-11-28, before any run; Kiln review round 4)
Problem: control_sc trains 15 epochs on UP train (14,687 tiles); fix_sc trains 15 epochs on UP train + pl_A (540-604 tiles Dhaka, 3,557-3,897 Punjab, 784-831 Chittagong), so fix_sc gets 4-27% more optimizer steps.
Arm control_sc_im: identical to control_sc (class-agnostic, from the same source weights, source train only, same settings and checkpoint selection) but epochs = round(15 × (14,687 + |pl_A|) / 14,687) for that run (Dhaka 16, Chittagong 16, Punjab 19). All 9 runs (3 regions × seeds 0-2), nano, Mac.
Reported: CA mAP50 on T; fix_sc − control_sc_im with grid-cell bootstrap CI (cell_bootstrap.py, seed 0, 2,000 resamples). The paper's claim "target pseudo-labels add beyond extra training" stands if the 9-run mean of fix_sc − control_sc_im is ≥ 3.0 and every CI > 0; otherwise the paper reports the smaller contribution as measured and weakens the claim. The paper's main table switches to whichever control is stronger per run.

## Grid-cell bootstrap disclosure (recorded 2026-11-28)
The registered main-test CI (Metric section above) was a tile bootstrap. The grid-cell block bootstrap used in the paper was adopted after the main results and review round 1 (tiles in a cell are spatially correlated). Point estimates and adopt/reject decisions are unchanged; the paper states this change explicitly.

## Border-strip correction (fixed 2026-11-28, before the corrected numbers are computed; Kiln review round 4)
SKDB tiles overlap, so the 111 "labelled kilns" count some kilns 2-3 times (85 unique at 30 m), and the recall/precision matching was not one-to-one. Corrected protocol for both imagery pipelines: deduplicate labelled kilns and detections (greedy, 30 m), then greedy one-to-one matching by distance within 75 m. Report corrected precision and recall with Wilson CIs for our chips and the SKDB imagery of the same kilns; the paper replaces the old numbers and states the correction. scripts/border_dedup.py.

## Competitor C3: ConfMix, horizontal-box track (fixed 2026-11-28, before any run)
ConfMix (Mattolin et al., WACV 2023; official code github.com/giuliomattolin/ConfMix at f4c0ef3) is YOLOv5-based with horizontal boxes, so it runs on a horizontal-box (HBB) version of the data: each oriented box → its axis-aligned bounding box, same tiles and splits. All arms share one YOLOv5s source model and its code base, so only the adaptation differs:
- source: YOLOv5s (COCO weights) trained on UP train, 3-class, img 128, 40 epochs (as our source), ConfMix's train.py with default hyperparameters; last.pt (ConfMix README).
- control_sc_hbb: source fine-tuned 15 epochs on UP train, --single-cls.
- ours_hbb: our recipe on this model: τ = lowest threshold with class-agnostic precision ≥ 0.90 on UP val (HBB IoU ≥ 0.5); shape prior = 1st-99th percentiles of UP-train box width, height and aspect (long/short); negatives = tiles with max score < 0.10; fine-tune 15 epochs on UP train + pseudo tiles, --single-cls.
- confmix: uda_train.py from the source weights, source = UP train, target = A tiles (unlabelled), 15 epochs (budget-matched), all ConfMix defaults otherwise (batch 16 at img 128 since the README's batch 2 is for 600-px images).
Regions Dhaka, Punjab, Chittagong; seed 0 (more if quota allows). Metric: class-agnostic HBB mAP50 on T (IoU ≥ 0.5, our evaluator with axis-aligned IoU, same conf 0.05 / NMS 0.5 / max 300), grid-cell CIs for ours_hbb − confmix. Reported whatever the outcome. If ConfMix fails to run unmodified, only minimal fixes for our data format/environment are allowed and listed.
Amendment (2026-11-28, before any C3 run): one uda_train.py epoch is min(source, target) batches of 8 source + 8 target images (122 batches on Dhaka), so "15 epochs" gives ConfMix far fewer images than ours_hbb. Added arm confmix_im: epochs = round(15 × (|UP train| + |pseudo tiles|) / (16 × batches per epoch)), so it sees as many images as ours_hbb. Both confmix (15 epochs, as registered) and confmix_im are reported; the paper compares with the better of the two. Kernel notes: control_sc_hbb is trained once (UP only, shared by all regions); --single-cls re-initialises YOLOv5's coupled output convs for control and ours alike; every arm keeps last.pt; ConfMix fixes its seed in code (seed 0 only).

### C3 run 2 (2026-11-28, before any ConfMix number exists)

Run 1 finished source, control_sc_hbb and ours_hbb, but all 6 ConfMix runs (confmix and confmix_im, 3 regions) crashed: `zip(train_loader_s, train_loader_t)` in `uda_train.py` pairs a full batch with the other loader's partial last batch, and `imgs_s*(1-mask) + imgs_t*mask` fails on the size mismatch. Minimal fix, added to the listed fixes: skip a batch whose source and target sizes differ (at most one per epoch; `nb` is already the shorter loader). Run 2 (`kaggle/nb_confmix_r2`) reuses run 1's source weights, epochs and arms unchanged and runs only the 6 ConfMix arms. Comparison rule unchanged: ours_hbb vs the better of confmix and confmix_im, per region, grid-cell CIs.

Observed in run 1 (recorded, not acted on): the YOLOv5s HBB base is weak (UP val CA HBB mAP50 52.74 vs about 80 for the OBB models; target T 9.9–22.4), and ours_hbb is below source on Dhaka (17.92 vs 21.31). The track stays as registered; the paper reports it as a low-accuracy regime.

## Exact-step control (fixed 2026-11-28 17:41, before any run; Kiln review round 6)

Motivation: control_sc_im matches fix_sc's step count only to whole epochs (0.1–3% more steps) and changes the epoch count, hence the LR schedule. Arm `control_sc_es`: the fix_sc recipe with every pseudo-labelled A tile (positive and negative) replaced by a UP train tile. D_es = |pl_A| tiles drawn uniformly without replacement from UP train (numpy rng seeded with the run seed), symlinked with their own labels into a separate folder; train on UP train + D_es, class-agnostic, 15 epochs, same batch, LR schedule and checkpoint rule (best UP-val fitness) as fix_sc. So it has exactly fix_sc's batch count and schedule and sees no target image.
Runs: nano, Dhaka, Punjab, Chittagong × seeds 0–2 (9 runs, Mac), then Rajshahi nano × seeds 0–2 (reported separately).
Rule: grid-cell paired bootstrap of fix_sc − control_sc_es (2,000 resamples, seed 0). The pseudo-label claim against this control holds if the 9-run mean is ≥ 3.0 and every CI > 0; otherwise it is reported as weakened. The main table's CA column becomes the strongest of control_sc, control_sc_im and control_sc_es per run (conservative for our method); the hierarchical bootstrap is rerun against it. Reported whatever the outcome.

## Exact-step replacement draws, Chittagong (fixed 2026-11-28 21:33, before any run; Kiln review round 7)

The exact-step control used one random set of replacement UP tiles per seed, and Chittagong seed 1 (41.75) drives much of the +8.34 mean. For each Chittagong seed 0–2, two more draws d = 1, 2 of D_es (numpy default_rng([seed, d])), everything else identical (same source weights, training seed, 15 epochs); arm control_sc_es_d1 / _d2. Report fix_sc − control per seed and draw with grid-cell CIs, and the per-seed mean over the 3 draws. The registered 9-run exact-step result is not re-decided. The Chittagong exact-step gain is called robust to the draw if all 9 seed-draw differences have CI > 0; otherwise the paper says it depends on the draw and gives the mean over draws.

## Exact-step control, Rajshahi YOLO11m (fixed 2026-11-29 02:55, before any run; Kiln review round 8)

The final configuration (YOLO11m) has only the 15-epoch control on Rajshahi. Its source weights were not kept, so a new Kaggle kernel (`kaggle/nb_yolo11m_raj_es`) reruns `size_run.py` (source, control_sc, fix_sc; same code, seeds 0–2, data and hyperparameters as the confirmation kernel) and then `ctl_es.py` (arm control_sc_es, draw 0) on each seed's own source weights and pl_A. Retraining on GPU is not bit-identical, so these source/fix_sc numbers are a rerun: the registered Rajshahi confirmation (NOT CONFIRMED) is not re-decided, and both sets of numbers are reported.
Rule: grid-cell paired bootstrap of fix_sc − control_sc_es within this rerun (2,000 resamples, seed 0). The YOLO11m gain is attributed to the pseudo-labelled target tiles if the 3-seed mean is ≥ 3.0 and every CI > 0; otherwise the paper keeps saying it is not attributed. Reported whatever the outcome. If the kernel hits Kaggle's time limit, finished seeds are reported and the rule is applied only if all 3 finish.

## C3 run 3: ConfMix seeds 1–2 at one fixed budget (fixed 2026-12-01, before any run; Kiln review round 9)

Round 9: the ConfMix comparison is single-seed and the paper compares with the better of two budgets chosen on target test. Run 3 (`kaggle/nb_confmix_r3`) repeats run 1+2 exactly (same code, fixes, data, YOLOv5s base recipe, τ and shape-prior rule) for seeds 1 and 2: source, control_sc_hbb, ours_hbb and confmix at the originally registered 15-epoch budget only. confmix_im is dropped for quota (it costs ~4× more); this budget choice is made after seeing seed 0, where 15 epochs beat image-matched on Dhaka and lost on Punjab and Chittagong, and the paper says so. Seed fix: ConfMix hard-codes its seeds (`init_seeds(1 + RANK)` in train.py, `init_seeds()` in uda_train.py); both get `+ C3_SEED`, so seed 0 is unchanged.
Rule: per region and seed, grid-cell paired bootstrap of ours_hbb − confmix (15 epochs), seeds 0–2. Ours "beats ConfMix" in a region if all 3 CIs > 0, "loses" if all 3 < 0, otherwise "mixed". The paper's ConfMix row becomes the 3-seed mean at the fixed budget; the seed-0 best-of-two numbers stay as a sensitivity note. The weak HBB base (UP val 52.74) is not changed and stays a stated limitation. If Kaggle quota or time ends early, finished seeds are reported and the rule is applied only to regions with all 3 seeds.
Correction (2026-12-03, after run 3, does not change the rule): the run-3 entry above says the 15-epoch budget lost to image-matched on Punjab and Chittagong at seed 0. That is wrong: results.md "C3 ConfMix, run 2" shows 15 epochs was better in all three regions (10.08 vs 6.47, 34.03 vs 31.97, 3.32 vs 1.94), so the fixed budget is ConfMix's better seed-0 budget everywhere.

## Fifth region: Khulna confirmation (fixed 2026-12-06, before any Khulna run; Kiln review round 10)

Round 10: the final configuration has no successful confirmation; the cheapest experimental fix is another untouched region under one frozen rule. Region chosen by the Rajshahi rule extended: the non-Indian SentinelKilnDB admin-1 region with the most labelled tiles after Dhaka, Punjab, Chittagong and Rajshahi. From research/region_counts.txt that is Bangladesh / Khulna (1,234 labelled of 2,171 tiles). Khulna has never been loaded, viewed or scored. Same A/T 0.1° grid split (prep.py, TARGET=Bangladesh:Khulna ONLY_TARGET=1), scored once.
Runs (Kaggle, two kernels): YOLO11m (`kaggle/nb_yolo11m_khulna`) and YOLO11n (`kaggle/nb_yolo11n_khulna`), seeds 0–2, arms source, control_sc, fix_sc, control_sc_es (draw 0), plus the three-seed fix_sc ensemble. Code, hyperparameters and recipe exactly as the Rajshahi kernels; nothing tuned.
Rules, fixed now:
1. Confirmation (final configuration, same rule as Rajshahi): YOLO11m ensemble ≥ YOLO11m source mean + 3.0 and every seed's fix_sc − source grid-cell CI > 0.
2. Attribution (same rule as the Rajshahi exact-step control): YOLO11m fix_sc − control_sc_es, 3-seed mean ≥ 3.0 and every CI > 0.
3. Nano: fix_sc − source and fix_sc − control_sc_es per seed with CIs, reported as in the Rajshahi nano paragraph (no separate claim).
All results reported whatever the outcome. If a kernel hits the time or quota limit, finished seeds are reported and rules 1–2 apply only with all 3 seeds.
