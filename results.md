# Kiln UP->Dhaka results

Verdict: NEEDS-GPU. One YOLO11n-OBB epoch took 1.30 h on the shared CPU server; even 10+4+4 epochs would exceed 24 h.

## Punjab (second target region) robustness, 2026-11-20 (rules.md Punjab rule)

| Seed | fix - control | 95% CI | fix - source |
| --- | --- | --- | --- |
| 0 | +5.53 | [4.26, 6.33] | +6.64 |
| 1 | +1.53 | [0.24, 2.34] | +2.20 |
| 2 | +4.61 | [3.38, 5.64] | +5.23 |
| mean | **+3.89** | | +4.69 |

Rule: mean fix-control >= 3 and every seed > 0. **PASS.** AdaBN collapses on Punjab too (about -29). Seed 1 fix stage was restarted once after Mac swap thrash (same config, no change to protocol). Outputs in work_pb_s{0,1,2}/; server copy deleted.

## Larger model: YOLO11s-OBB, Dhaka, seed 0 (Kaggle T4, 2026-11-20; rules.md "Larger model")

Tile count matched (26,559). Dhaka T tiles, CA mAP50:

| Arm | YOLO11s | YOLO11n (seed 0, for reference) |
| --- | --- | --- |
| source-only | 59.16 | 49.53 |
| control (extra UP fine-tune) | 51.24 | 49.62 |
| fix (pseudo-labels + shape filter) | 59.98 | 55.46 |
| AdaBN | 21.17 | 12.25 |

- fix − control **+8.73, CI [5.96, 11.70] → PASS** by the pre-registered rule.
- **Caveat (important for the paper):** fix − source is only +0.81, CI [-1.03, 3.28]. The larger model already transfers better (source 59.2 vs 49.5), and the extra UP-only fine-tune *hurts* it (control − source −7.92). With YOLO11s the fix mainly prevents that loss rather than adding over the source model.
- Fix − source over all runs so far: nano Dhaka +5.93 / +6.33 / +0.34, nano Punjab +6.64 / +2.20 / +5.23, small Dhaka +0.81. The paper must report fix vs source-only as well as vs the compute-matched control, and say the gain shrinks with a stronger source model.
- UP test unchanged (fix 79.6 vs source 79.4 is within noise; see work_yolo11s/results.md). Outputs in work_yolo11s/ (weights not downloaded).

## Iterative pseudo-labelling, round 2 (nano, Mac, 2026-11-20; rules.md "Iterative pseudo-labelling")

| Run | fix (r1) − source | fix_r2 − source | fix_r2 − fix | round-2 pseudo boxes / hidden precision (r1) |
| --- | --- | --- | --- | --- |
| Dhaka seed 0 | +5.93 | +1.05 | **−4.88** | 734 / 0.73 (592 / 0.68) |
| Dhaka seed 1 | +6.33 | +1.36 | **−4.97** | 797 / 0.75 |

- Rule needs mean fix_r2 − fix ≥ 1 with ≥ 5 of 6 runs positive. Two of six are clearly negative, so the rule cannot pass: **round 2 rejected**; the remaining four runs were stopped to free the GPU (decision log).
- Puzzle worth explaining in the paper: round-2 labels are more numerous *and* more precise against the hidden labels, yet the model trained on them is ~5 points worse. Candidate reasons: the round-1 model's confident boxes are biased toward kilns it already detects (less new information, more confirmation), or more pseudo-positive tiles shift the class balance. Test later with a per-class / per-size breakdown of round-1 vs round-2 labels.

## Larger model, generality: YOLO11s, Dhaka seeds 0-2 (Kaggle T4, 2026-11-21; rules.md "Larger model, generality")

| Seed | source | control | fix | AdaBN | fix − control [CI] | fix − source [CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 59.16 | 51.24 | 59.98 | 21.17 | +8.73 [5.96, 11.70] | +0.81 [−1.03, 3.28] |
| 1 | 58.35 | 57.49 | 63.02 | 17.98 | +5.54 [3.20, 7.93] | +4.67 [2.45, 6.73] |
| 2 | 58.22 | 57.04 | 59.79 | 18.80 | +2.76 [0.72, 5.01] | +1.57 [−0.42, 3.90] |
| mean | 58.58 | 55.26 | **60.93** | 19.32 | **+5.68** | **+2.35** |

- Seed 0 reproduced the first YOLO11s run exactly (deterministic CUDA).
- Rule vs control: mean ≥ 3 and every seed > 0 → **PASS**.
- "Beats source" rule (mean ≥ 2 and every seed's CI lower bound > 0): mean +2.35 but seeds 0 and 2 CIs include 0 → **not claimed**. Paper wording: the small model "matches or exceeds the source model (+2.4 on average) and avoids the control's loss".
- Punjab runs crashed (CUDA OOM: the pipeline passed all 7,813 A tiles to one predict call). Fixed by predicting in chunks of 512 (memory only, results unchanged); re-run queued on Kaggle.

## Larger model, generality: complete run (YOLO11s, Kaggle v2, 2026-11-21) — reported result
Kernel v2 (chunked prediction fix) re-ran all six runs in one session. Fix − control / fix − source (CA mAP50, 95% CI):

| Run | fix − control | fix − source |
| --- | --- | --- |
| Dhaka s0 | +8.43 [5.78, 11.19] | +0.51 [−1.41, 3.13] |
| Dhaka s1 | +6.55 [4.26, 9.35] | +5.69 [3.52, 8.02] |
| Dhaka s2 | +3.68 [1.43, 6.03] | +2.49 [0.48, 4.80] |
| Punjab s0 | +3.16 [2.22, 4.42] | +2.93 [1.82, 3.81] |
| Punjab s1 | +2.85 [2.03, 4.17] | +3.80 [2.79, 4.89] |
| Punjab s2 | +3.58 [2.66, 4.73] | +2.14 [1.00, 2.90] |

- Rule vs control (mean ≥ 3, every seed > 0): Dhaka +6.22 **PASS**; Punjab +3.20 **PASS**.
- "Beats source" rule (mean ≥ 2, every CI lower bound > 0): Dhaka mean +2.90 but s0 CI includes 0 → not claimed; **Punjab mean +2.96, all CIs > 0 → claimed.**
- Punjab absolute (source / control / fix / AdaBN): s0 63.77 / 63.54 / 66.70 / 35.27; s1 63.49 / 64.44 / 67.29 / 37.33; s2 65.37 / 63.92 / 67.51 / 36.60.
- **Correction:** the v1 kernels gave Dhaka s0 +8.73 twice (identical), but v2 gives +8.43, and s1/s2 also differ from v1 (+5.54 → +6.55, +2.76 → +3.68). Source and control numbers are bit-identical between v1 and v2 (e.g. Dhaka s0 source 59.16, control 51.24); only the fix arm differs (s0 59.98 → 59.68, s1 63.02 → 64.04, s2 59.79 → 60.72). The variation comes from the pseudo-label step/fine-tune (v2 predicts in chunks of 512; with OBB NMS and fp ordering this can change borderline boxes), not from the session. Spread up to ~1 mAP50. The v2 set is reported because all six runs come from one session; v1 numbers stay above for transparency.

## Class-agnostic and clean-tile variants: final, 6 nano runs (Mac, 2026-11-21; rules.md "Class-agnostic and clean-tile pseudo-labels")

CA mAP50 on target T:

| Run | source | fix | fix_clean | control_sc | **fix_sc** | fix_clean_sc |
| --- | --- | --- | --- | --- | --- | --- |
| Dhaka s0 | 49.53 | 55.46 | 54.53 | 51.61 | **59.13** | 56.50 |
| Punjab s0 | 58.59 | 65.23 | 64.64 | 63.19 | **66.29** | 66.57 |
| Dhaka s1 | 51.95 | 58.28 | 56.76 | 51.47 | **58.47** | 59.15 |
| Punjab s1 | 59.24 | 61.44 | 62.94 | 62.02 | **66.02** | 67.85 |
| Dhaka s2 | 55.63 | 55.97 | 55.35 | 51.94 | **61.07** | 59.46 |
| Punjab s2 | 59.53 | 64.75 | 61.69 | 63.24 | **66.57** | 65.43 |

X − fix (rule: mean ≥ 1.5 over 6 runs and ≥ 5/6 better):
- **fix_sc: +3.67 / +1.06 / +0.19 / +4.58 / +5.10 / +1.82; mean +2.74; 6/6 → ADOPTED (main method).**
- fix_clean_sc: +1.04 / +1.34 / +0.87 / +6.41 / +3.49 / +0.68; mean +2.31; 6/6 → adopted (secondary).
- fix_clean: −0.93 / −0.59 / −1.52 / +1.50 / −0.62 / −3.06 → rejected.

fix_sc vs source (95% CI): +9.60 [6.99, 12.43], +7.69 [6.40, 8.73], +6.52 [4.02, 9.10], +6.78 [5.69, 8.07], +5.44 [3.14, 7.92], +7.05 [6.11, 8.43]; **mean +7.18, every CI > 0** (original fix: mean +4.45, Dhaka s2 +0.34 n.s.).
fix_sc vs control_sc: +7.52, +3.10, +7.00, +4.00, +9.13, +3.33 (all CIs > 0).
- Dhaka s0 fix_sc is from the re-run after the symlink repair; the first (invalid) value is not used.
- **Caveat (per-class):** fix_sc is a single-class detector, so it cannot report kiln type (per-class AP 0 by construction). The 3-class models classify poorly on target anyway: Dhaka FCBK AP 5.5-7.7 and Zigzag 24.5-34.2 (vs CA 50-58); Punjab FCBK 29-34, Zigzag 10-13. Type recovery is a separate step (ideas list).

## Two-stage kiln type (server CPU, 2026-11-21; rules.md "Two-stage kiln type", analysis)

| Run | fix CA / FCBK / Zigzag | two-stage CA / FCBK / Zigzag | source CA / FCBK / Zigzag |
| --- | --- | --- | --- |
| work | 55.46 / 5.50 / 28.01 | 59.13 / 5.61 / 26.59 | 49.53 / 7.70 / 24.54 |
| work_s1 | 58.28 / 6.73 / 34.17 | 58.47 / 4.63 / 30.21 | 51.95 / 5.73 / 31.77 |
| work_s2 | 55.97 / 6.23 / 27.72 | 61.07 / 4.70 / 23.96 | 55.63 / 6.40 / 31.57 |
| work_pb_s0 | 65.23 / 32.36 / 11.45 | 66.29 / 30.47 / 11.91 | 58.59 / 30.13 / 10.03 |
| work_pb_s1 | 61.44 / 30.43 / 11.65 | 66.02 / 28.87 / 12.47 | 59.24 / 29.32 / 10.93 |
| work_pb_s2 | 64.75 / 34.28 / 12.80 | 66.57 / 32.68 / 11.66 | 59.53 / 32.07 / 10.77 |

- Two-stage keeps the class-agnostic detection gain (CA = fix_sc) and recovers kiln type at roughly the 3-class level: FCBK within ±2, Zigzag 0-4 points lower on Dhaka, about equal on Punjab. Per-class AP on target is low for every model (Dhaka FCBK < 8): type transfer across regions is an open problem, but adaptation costs little type accuracy.
- Paper: report fix_sc as the detector and two-stage typing as the output, with this table.

## Third region: Chittagong, Bangladesh (Mac, nano, 2026-11-21; rules.md "Third target region") — PASS

A: 1,619 tiles / 1,108 boxes; T: 1,495 tiles / 959 boxes. CA mAP50 on T:

| Seed | source | control | AdaBN | fix | control_sc | **fix_sc** | fix − control [CI] | **fix_sc − source [CI]** | fix_sc − control_sc [CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 47.81 | 43.48 | 15.19 | 58.24 | 56.03 | **65.39** | +14.76 [11.44, 17.59] | +17.57 [14.42, 20.81] | +9.35 [6.58, 12.25] |
| 1 | 50.73 | 51.83 | 19.87 | 56.91 | 57.07 | **61.01** | +5.08 [1.95, 8.58] | +10.28 [6.83, 13.37] | +3.94 [1.15, 7.10] |
| 2 | 49.14 | 46.67 | 20.96 | 59.92 | 57.78 | **62.68** | +13.25 [9.29, 16.39] | +13.54 [9.92, 16.64] | +4.90 [1.94, 7.44] |
| mean | 49.23 | 47.33 | 18.67 | 58.36 | 56.96 | **63.03** | **+11.03** | **+13.80** | +6.06 |

- Rule 1 (fix − control mean ≥ 3, every seed > 0): **PASS**. Rule 2 (fix_sc − source mean ≥ 3, every CI > 0): **PASS**.
- Largest gains of the three regions: Chittagong is far from UP (coastal, hilly) and the shift is severe (source 49, AdaBN collapses to 19).
- Server data folder the server data folder deleted; counts kept in research/region_counts.txt.

## Nepal Terai demonstration (Mac, 2026-11-21; rules.md "Nepal Terai demonstration")
- Imagery: 2,598 chips (128x128, 10 m) over Bara/Parsa bbox from 4 near-cloud-free Sentinel-2 L2A scenes (Jan-Mar 2025; 45RUK, 45RTK, 45RTL, 45RUL). Radiometric map fitted on Dhaka (`data/nepal/radiometric_map.json`): L2A p2/p50/p98 mapped close to SentinelKilnDB tile values.
- Pseudo-labels from the nano source model: 137 boxes on 130 chips (τ 0.48); 1,174 negative chips; 1,294 dropped.
- Class-agnostic fine-tune → **299 detections on 261 chips** (conf ≥ 0.25); source model alone: 777 detections.
- Visual inspection of 20 random detections (`work_nepal/nepal_detections_grid.png`): most are compact bright rectangular structures in farmland near settlements/roads, consistent with kilns at 10 m; at least 2 are clear false positives in the forested Chure hills (north edge of the bbox). No accuracy claim: no labels.
- Validation set for a human check: `research/nepal_check_40.csv` (40 random detections with Google Maps satellite links; fill is_kiln).
- **40-point check, first pass (labels by an AI assistant via Google Maps satellite view, 2026-11-21; awaiting the author's review, `research/nepal_check_40.csv`):** 14 yes, 23 no, 3 unsure → precision 35% at conf ≥ 0.25 (38% excluding unsure). Precision rises with score: ≥ 0.4: 9/21 (43%); ≥ 0.5: 6/10 (60%); ≥ 0.6: 6/8 (75%). Google labels ("itta udyog", brick industry) confirm 6 of the 14.
- False-positive types: red/orange roofs and factory sheds (4), forest/hill clearings and roads (5), river sand and bare riverbed (3), bare ground/excavation/road works (4), crop fields and open town fields (7).
- Interpretation: the method transfers to Nepal at high confidence but the default 0.25 threshold is too low for an unseen country; red roofs and bare sand are the main confusers. Not a headline result until the author reviews the labels.

## YOLO11s with the adopted method (Kaggle, 2026-11-21/22; rules.md "Class-agnostic and clean-tile pseudo-labels", larger-model follow-up)
| Run | source | control | fix (3-class) | control_sc | **fix_sc** | fix_clean_sc | fix_sc − source [CI] | fix_sc − fix [CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dhaka s0 | 59.16 | 51.24 | 59.68 | 53.64 | **62.93** | 65.05 | +3.77 [1.17, 6.55] | +3.25 [0.46, 5.63] |
| Dhaka s1 | 58.35 | 57.49 | 64.04 | 58.81 | **65.69** | 64.88 | +7.34 [4.65, 10.00] | +1.65 [−0.95, 3.95] |
| Dhaka s2 | 58.22 | 57.04 | 60.72 | 57.33 | **63.17** | 60.62 | +4.94 [2.91, 7.60] | +2.45 [0.51, 4.78] |
| Punjab s0 | 63.77 | 63.54 | 66.70 | 64.56 | **70.66** | 69.51 | +6.90 [5.67, 7.80] | +3.96 [2.88, 4.87] |
| Punjab s1 | 63.49 | 64.44 | 67.29 | 64.74 | **69.15** | 70.77 | +5.66 [4.45, 6.50] | +1.86 [0.63, 2.58] |
| Punjab s2 | 65.37 | 63.92 | 67.51 | 66.84 | **71.40** | 70.64 | +6.03 [4.84, 6.93] | +3.89 [2.91, 4.94] |
- **fix_sc beats the source model in all 6 YOLO11s runs (mean +5.77, every CI > 0)**, so the "beats source" claim now holds for the larger model in both regions (the 3-class fix could not claim it on Dhaka). fix_sc − fix mean +2.84.

## Duplicate-class boxes (Mac, 2026-11-22; rules.md "Duplicate-class boxes") — hypothesis REJECTED
CA mAP50 on adaptation half A, seed 0:
| Region | source | source + class-agnostic NMS | control_sc | share of control_sc gain explained |
| --- | --- | --- | --- | --- |
| Chittagong | 44.40 | 44.22 (−0.18) | 50.14 (+5.74) | −0.03 |
| Dhaka | 47.46 | 47.18 (−0.27) | 49.92 (+2.46) | −0.11 |
| Punjab | 58.88 | 59.36 (+0.48) | 63.70 (+4.82) | 0.10 |
- Rule needs ≥ 0.5 on Chittagong; got −0.03 → duplicates do NOT explain the class-agnostic gain. Cause left open in the paper (untested candidate: confidence split between classes for ambiguous kilns).
- Also measured (test T, threshold 0.25, mean of 3 seeds; scripts/fp_analysis.py): false alarms on kiln-free tiles — Chittagong source 505 / control_sc 686 / fix_sc 342; Punjab 435 / 656 / 245; Dhaka 4.7 / 7.0 / 6.7 (only 60 empty tiles).

## Nepal demo: country split and border-strip validation (2026-11-22; rules.md "Border-strip validation")
- Country split (geoBoundaries NPL ADM0, data/borders/npl_adm0.geojson): demo chips 2,598 → 2,205 in Nepal, 393 in India (Bihar); adapted detections 299 → 276 in Nepal, 23 in India; 40-point sample points 11, 13, 16 are in India. SentinelKilnDB has 192 tiles in the demo bbox, all in India (none in Nepal); its 67 Natural-Earth "Nepal" tiles lie elsewhere.
- Border strip (SKDB hand-validated labels, 2023-24; our 2025 L2A chips; 75 m rule): 111 labelled kilns covered by our chips. Score ≥ 0.25: precision 5/8 = 62% (Wilson CI 31-86), recall 12/111 = 11% (6-18). Score ≥ 0.6: no detections.
- Same models on the SKDB tiles of the strip (SKDB imagery, CPU, scripts/border_skdb_eval.py): Nepal-adapted CA mAP50 72.8, recall@0.25 0.74, precision 0.79; Dhaka source s0 68.3 / 0.74 / 0.73; Dhaka fix_sc s0 71.0 / 0.75 / 0.75 (242 kilns, 192 tiles).
- Rule (recall on SKDB imagery ≥ 3× recall on our chips): 0.74 vs 0.11 → PASS: the Nepal recall gap comes mainly from our imagery pipeline (L2A + linear radiometric map), not from the region. Paper: the demo's low recall is a pipeline limitation; matching the training data's processing is required before deployment.

## Nepal 40-point check, final (2026-11-22; rules.md "labelling rule")
- 37 of 40 points in Nepal (11, 13, 16 in India). Pin-based second pass with the 75 m rule (research/nepal_check_40.csv, column ai_pass2); author reviewed and checked disputed points 5, 8, 15, 34, 37.
- Precision (unsure counted as errors): ≥0.25 12/37 = 32% (Wilson 20-49); ≥0.4 9/21 = 43%; ≥0.5 6/10 = 60% (31-83); ≥0.6 6/8 = 75% (41-93). First and second pass disagree only on point 20 (unsure → no).

## I3 seed ensemble (CPU, 2026-11-22; rules.md "Improvement round") — ADOPTED by rule, not confirmed on Chittagong
Union of the three seeds' fix_sc detections, rotated NMS 0.5 (score = max). CA mAP50 on T (single-seed values reproduce the saved MPS evaluations exactly):
| Region | seeds | mean single | ensemble | gain |
| --- | --- | --- | --- | --- |
| Dhaka (dev) | 59.13 / 58.47 / 61.07 | 59.56 | 60.73 | +1.18 |
| Punjab (dev) | 66.29 / 66.02 / 66.57 | 66.29 | 68.79 | +2.50 |
| Chittagong (confirmatory, reported) | 65.39 / 61.01 / 62.68 | 63.03 | 62.77 | −0.25 |
- Rule (≥ 1.0 in both development regions): met → adopted for the final configuration; Chittagong shows no gain, so the Rajshahi confirmation decides whether the paper recommends it.

## Improvement round and competitors (2026-11-22 night; rules.md "Component ablations", "Improvement round", C1)
CA mAP50 on T (scripts/collect_arms.py):
| run | source | fix_sc | abl_noshape | abl_noneg | abl_plain | fix_sc_r2 (I2) | Tent (C1) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dhaka s0 | 49.53 | 59.13 | 58.02 | 58.57 | 55.36 | 58.81 | 34.75 |
| Dhaka s1 | 51.95 | 58.47 | | | | 61.18 | 38.49 |
| Dhaka s2 | 55.63 | 61.07 | | | | 61.26 | 41.48 |
| Punjab s0 | 58.59 | 66.29 | 67.51 | 67.65 | 68.33 | 66.87 | 32.53 |
| Punjab s1 | 59.24 | 66.02 | | | | 60.83 | 34.09 |
| Punjab s2 | 59.53 | 66.57 | | | | 67.35 | 34.18 |
| Chittagong s0 | 47.81 | 65.39 | 56.98 | 62.96 | 60.65 | | 32.12 |
| Chittagong s1 | 50.73 | 61.01 | | | | | 38.46 |
| Chittagong s2 | 49.14 | 62.68 | | | | | 37.65 |
- Ablation rule (fix_sc − ablation: mean ≥ 1.0 over 3 regions, ≥ 2/3 positive): shape prior +1.11/−1.22/+8.41, mean +2.77 → USEFUL; target negatives +0.56/−1.36/+2.43, mean +0.54 → NOT NEEDED (kept in the recipe: no evidence of harm, mean positive); both (plain) +3.77/−2.04/+4.74, mean +2.16 → USEFUL. On Punjab every reduced variant is slightly better: the filters matter most where false positives dominate (Chittagong).
- I2 second class-agnostic round (adopt if mean ≥ 1.0 and ≥ 5/6 positive): −0.32/+2.71/+0.19/+0.58/−5.19/+0.78, mean −0.21 → REJECTED (as for the 3-class round 2).
- I1 YOLO11m seed 0 (Kaggle): Dhaka source 60.75 / control_sc 58.10 / fix_sc 65.97; Punjab 65.84 / 69.30 / 72.71; UP val 81.89. fix_sc(m) − fix_sc(s): Dhaka +3.04, Punjab +2.05 → both ≥ 1.0 → YOLO11m ADOPTED for the final configuration.
- C1 Tent collapses in all 9 runs (32.1-41.5 vs source 47.8-59.5), like AdaBN.

## Rajshahi confirmation, nano (Mac, 2026-11-23; rules.md "Final configuration" + amendment) — PASSES for nano
Fourth target region, untouched until now. A 654 tiles / 860 kilns, T 699 / 965. UP-only arms reused from the matching seed runs.
| Seed | source | control_sc | fix_sc | fix_sc − source [grid-cell CI] | fix_sc − control_sc [CI] |
| --- | --- | --- | --- | --- | --- |
| 0 | 64.13 | 62.39 | 69.05 | +4.92 [1.81, 8.23] | +6.66 [3.99, 10.04] |
| 1 | 63.62 | 66.73 | 69.02 | +5.40 [1.60, 8.21] | +2.29 [−0.37, 5.46] |
| 2 | 67.62 | 68.73 | 71.47 | +3.85 [1.19, 7.10] | +2.74 [−0.36, 6.08] |
| mean | 65.12 | 65.95 | 69.85 | +4.73 | +3.90 |
- 3-seed ensemble: 72.51 (+2.66 over the single-seed mean; +7.39 over the source mean). Ensemble also helps here (it did not on Chittagong).
- Rule (ensemble ≥ source mean + 3 and every seed's fix_sc − source CI > 0): met for nano. The YOLO11m arms (final configuration) wait for GPU time.
- Rajshahi is the least shifted region so far (source 65, close to Punjab), so the gain is smaller than on Chittagong.

## C2 mean-teacher-style self-training (Mac, 2026-11-23; rules.md C2), seed 0
| Region | source | mean teacher (C2) | C2b (τ recalibrated) | fix_sc |
| --- | --- | --- | --- | --- |
| Chittagong | 47.81 | 50.49 | 46.80 | 65.39 |
| Dhaka | 49.53 | 45.34 | 41.30 | 59.13 |
| Punjab | 58.59 | 61.16 | 64.35 | 66.29 |
| mean | 51.98 | 52.33 | 50.82 | 63.60 |
- Pseudo-boxes on Chittagong fell 588 → 54 in the first 4 epochs (score drift of the EMA teacher against a fixed τ), then recovered to 628.
- C2b recalibrates τ each epoch (τ drifts 0.45→0.35 on Punjab, pseudo-boxes up to ~4,100); it helps Punjab (+3.2 over C2) but hurts Chittagong and Dhaka (−3.7, −4.0). By the rule, C2 (higher mean) is the paper's mean-teacher row; both stated.
- Both stay below fix_sc in every region (by 1.9–17.8 points); on Dhaka both are below source only.

## Canonical record for paper numbers (2026-11-23, after Kiln review round 3)
Main-table CIs are the grid-cell (0.1°) paired block bootstrap, 2,000 resamples, rng seed 0 (scripts/cell_bootstrap.py; output logs/cell_bootstrap_main.log). The tile-bootstrap CIs earlier in this file are superseded for the paper.

| Region | Run | fix_sc − source [cell CI] | fix_sc − control_sc [cell CI] | cells |
| --- | --- | --- | --- | --- |
| Dhaka | s0 | +9.60 [6.50, 12.38] | +7.52 [5.04, 10.58] | 116 |
| Dhaka | s1 | +6.52 [3.34, 9.12] | +7.00 [3.88, 9.46] | 116 |
| Dhaka | s2 | +5.44 [2.89, 8.15] | +9.13 [6.58, 11.88] | 116 |
| Punjab | s0 | +7.69 [6.29, 8.96] | +3.10 [1.94, 4.24] | 657 |
| Punjab | s1 | +6.78 [5.29, 8.41] | +4.00 [2.97, 5.49] | 657 |
| Punjab | s2 | +7.05 [5.75, 8.70] | +3.33 [2.11, 4.65] | 657 |
| Chittagong | s0 | +17.57 [12.37, 22.79] | +9.35 [6.47, 12.86] | 128 |
| Chittagong | s1 | +10.28 [6.32, 14.26] | +3.94 [0.90, 7.18] | 128 |
| Chittagong | s2 | +13.54 [8.43, 18.25] | +4.90 [1.89, 7.78] | 128 |

- False alarms and recall at score 0.25 (scripts/fp_analysis.py, logs/fp_analysis.log, mean of 3 seeds): Chittagong recall source 0.75 / control_sc 0.74 / fix_sc 0.77; Punjab 0.64 / 0.68 / 0.69; Dhaka 0.72 / 0.71 / 0.74.
- UP test CA mAP50 (logs/uptest_summary.log, from work*/progress.log): source 75.84–76.20; control_sc 79.38–79.43; fix_sc 77.35–79.61 (Dhaka s0 uses the post-repair re-run 78.79; the first 79.38 is invalid).
- Analysis numbers recorded in research/01-findings-log.md: missing labels 395/796, clean-tile 328/540 and 83 (line 17, from work/pseudo*.json); FCBK class-correct 22%/19% (line 63); gain–source-accuracy r = −0.74 (line 13).
- Round-3 review fixes (decisions): Rajshahi described as a nano evaluation, not the final-configuration confirmation (still pending, rules.md); target negatives called "not needed" per the ablation rule and kept only because held-out runs froze them; competitor scope stated as simple baselines + one mean-teacher-style implementation.

## C2 mean teacher, seeds 1-2 (Mac, 2026-11-23; rules.md C2 'more seeds if time allows')
| Region | MT s0 / s1 / s2 | MT mean | source mean | fix_sc mean | fix_sc − MT (per seed) |
| --- | --- | --- | --- | --- | --- |
| Chittagong | 50.49 / 51.32 / 56.98 | 52.93 | 49.23 | 63.03 | +14.90 / +9.69 / +5.70 |
| Dhaka | 45.34 / 44.76 / 47.54 | 45.88 | 52.37 | 59.56 | +13.79 / +13.71 / +13.53 |
| Punjab | 61.16 / 59.16 / 63.52 | 61.28 | 59.12 | 66.29 | +5.13 / +6.86 / +3.05 |
- fix_sc beats the mean teacher in all 9 seed-region pairs (+3.05 to +14.90). MT is below source on Dhaka in all 3 seeds (mean −6.5); above source on Chittagong (+3.7 mean) and Punjab (+2.2 mean).

## Border-strip correction (2026-11-28; rules.md "Border-strip correction"; scripts/border_dedup.py, logs/border_dedup.log)
- The 111 labelled kilns were 85 unique kilns (overlapping SKDB tiles); earlier matching was not one-to-one.
- Corrected, our 2025 L2A chips, score ≥ 0.25: precision 5/8 = 62% (Wilson 31-86), recall 5/85 = 6% (3-13). Score ≥ 0.6: no detections.
- Corrected, SKDB imagery of the same 85 kilns: recall 69/85 = 81% (72-88).
- Supersedes 12/111 = 11% and 91/111 = 82%. Conclusion unchanged (imagery pipeline, not region, limits recall); the paper now names the bundled pipeline factors.

- Pseudo-label tiles per run (pos/neg, from work*/pl_A/labels): Dhaka 482/58, 547/57, 533/57; Punjab 2331/1226, 2428/1340, 2766/1131; Chittagong 494/290, 484/326, 554/277.

## C3 ConfMix HBB track, run 1 (Kaggle, seed 0; kaggle/out_confmix/c3_results.json)

YOLOv5s, img 128, class-agnostic HBB mAP50 on T. UP val source 52.74; τ 0.43.

| Region | source | control_sc_hbb | ours_hbb | confmix | confmix_im |
| --- | --- | --- | --- | --- | --- |
| Dhaka | 21.31 | 23.86 | 17.92 | crashed | crashed (116 ep) |
| Punjab | 22.40 | 28.60 | 29.95 | crashed | crashed (16 ep) |
| Chittagong | 9.88 | 11.22 | 12.39 | crashed | crashed (70 ep) |

- Pseudo-labels at τ 0.43 are sparse (pos/neg tiles): Dhaka 326/43, Punjab 100/1839, Chittagong 240/178; most A tiles dropped.
- ConfMix crash and fix: rules.md "C3 run 2". Run 2 pushed 2026-11-28 (kiln-confmix-hbb-r2).

## Iteration-matched control (rules.md "Iteration-matched control"; logs/cell_bootstrap_im.log)

control_sc_im = class-agnostic source-only fine-tune, epochs scaled so it takes as many steps as fix_sc (Dhaka/Chittagong 16, Punjab 19). CA mAP50 on T and grid-cell 95% CIs (2,000 resamples, seed 0).

| Run | control_sc_im | fix_sc − control_sc_im | control_sc_im − control_sc | fix_sc − stronger control |
| --- | --- | --- | --- | --- |
| Dhaka s0 | 48.14 | +10.99 [8.15, 13.58] | −3.47 [−5.44, −0.60] | +7.52 |
| Dhaka s1 | 50.60 | +7.87 [4.82, 10.67] | −0.87 [−4.06, 1.64] | +7.00 |
| Dhaka s2 | 57.30 | +3.77 [1.25, 6.86] | +5.36 [3.03, 7.94] | +3.77 |
| Punjab s0 | 65.83 | +0.45 [−0.68, 1.64] | +2.64 [1.50, 3.70] | +0.45 |
| Punjab s1 | 57.71 | +8.31 [7.00, 9.96] | −4.31 [−5.54, −2.99] | +4.00 |
| Punjab s2 | 63.48 | +3.09 [1.93, 4.39] | +0.24 [−0.77, 1.30] | +3.09 |
| Chittagong s0 | 53.54 | +11.84 [8.65, 15.10] | −2.49 [−5.70, 0.97] | +9.35 |
| Chittagong s1 | 62.51 | −1.49 [−4.44, 1.72] | +5.44 [1.98, 8.93] | −1.49 |
| Chittagong s2 | 64.49 | −1.81 [−4.85, 1.47] | +6.71 [3.43, 9.79] | −1.81 |

- **Rule outcome: WEAKEN.** 9-run mean fix_sc − control_sc_im +4.78 (≥ 3.0) but 3 of 9 CIs include 0 (Punjab s0, Chittagong s1, s2).
- Against the stronger control per run (main-table rule): mean +3.54; CI > 0 in 6/9 runs; Chittagong 1/3.
- The source-only fine-tune is unstable across step counts: one more epoch (Dhaka, Chittagong) or four (Punjab) moves it by −4.3 to +6.7 points. fix_sc − source is unaffected.

## Hierarchical bootstrap of the 9-run mean (post hoc, review round 5; scripts/hier_bootstrap.py, logs/hier_bootstrap.log)

Seeds resampled within region; grid cells drawn once per region and shared by its drawn seeds (all seeds score the same tiles); 2,000 resamples, rng seed 0; stronger control chosen per run on the full test set.

- fix_sc − source: +9.39, 95% CI [7.26, 11.58]
- fix_sc − stronger of two CA controls (before the exact-step control existed): +3.54, 95% CI [1.33, 6.13]; superseded by the strongest-of-three result in "Exact-step control" (+3.19 [1.26, 5.31])
- Superseded (review round 6): first version drew cells independently per seed, which broke the pairing; it gave [7.68, 11.13] and [1.45, 6.10].
- Does not cover region selection (3 regions).

## Final configuration on Rajshahi: YOLO11m (Kaggle; kaggle/out_raj11m; logs/cell_bootstrap_raj11m.log)

| Seed | source | control_sc | fix_sc | fix_sc − source [95% CI] | fix_sc − control_sc [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0 | 71.49 | 71.01 | 74.99 | +3.51 [1.30, 6.33] | +3.99 [1.93, 6.32] |
| 1 | 71.87 | 70.88 | 76.91 | +5.04 [2.57, 7.87] | +6.03 [2.81, 8.86] |
| 2 | 72.72 | 68.46 | 74.46 | +1.74 [−1.33, 4.80] | +6.00 [1.57, 10.13] |

- Ensemble of the 3 fix_sc seeds 76.22; source mean 72.03 → +4.19.
- **Rule outcome: NOT CONFIRMED.** Gain ≥ 3 holds, but seed 2's CI includes 0.
- τ 0.44 (s0); pseudo tiles 471 pos / 43 neg.

## C3 ConfMix, run 2 (kaggle/out_confmix_r2; logs/c3_bootstrap.log)

CA HBB mAP50 on T, seed 0, grid-cell CIs.

| Region | source | control_sc_hbb | ours_hbb | confmix | confmix_im | ours − best ConfMix | best ConfMix − source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dhaka | 21.31 | 23.86 | 17.92 | 10.08 | 6.47 | +7.84 [6.01, 9.92] | −11.23 [−13.69, −9.07] |
| Punjab | 22.40 | 28.60 | 29.95 | 34.03 | 31.97 | −4.08 [−5.50, −2.48] | +11.63 [10.13, 12.91] |
| Chittagong | 9.88 | 11.22 | 12.39 | 3.32 | 1.94 | +9.07 [6.40, 12.01] | −6.55 [−8.97, −4.58] |

- Ours beats the better ConfMix arm on Dhaka and Chittagong and loses on Punjab (CIs exclude 0 in all three).
- ConfMix collapses below source on the two regions with small adaptation sets (976 and 1,619 A tiles) and gains most where A is large (Punjab 7,813).
- Ours is also below source on Dhaka in this track. Whole track is a weak-base regime (UP val 52.7).
- Fixes applied to ConfMix: kaggle/out_confmix_r2/c3_results.json "fixes".

## Exact-step control (rules.md "Exact-step control"; logs/cell_bootstrap_es.log, logs/hier_bootstrap.log)

control_sc_es = fix_sc recipe with every pseudo-labelled A tile replaced by a sampled UP train tile (same batches, schedule, 15 epochs).

| Run | control_sc_es | fix_sc − control_sc_es [95% CI] | control_sc_es − control_sc |
| --- | --- | --- | --- |
| Dhaka s0 | 52.57 | +6.56 [4.16, 9.59] | +0.95 [−1.70, 3.58] |
| Dhaka s1 | 50.03 | +8.44 [5.81, 10.97] | −1.45 [−4.16, 0.58] |
| Dhaka s2 | 50.48 | +10.59 [8.03, 13.37] | −1.46 [−3.96, 1.33] |
| Punjab s0 | 62.58 | +3.71 [2.57, 4.92] | −0.61 [−1.73, 0.32] |
| Punjab s1 | 57.57 | +8.46 [7.35, 10.30] | −4.45 [−5.83, −3.45] |
| Punjab s2 | 61.91 | +4.67 [3.67, 6.24] | −1.34 [−2.61, −0.61] |
| Chittagong s0 | 58.29 | +7.10 [3.84, 10.59] | +2.25 [−1.12, 5.98] |
| Chittagong s1 | 41.75 | +19.26 [15.38, 23.02] | −15.32 [−19.00, −11.44] |
| Chittagong s2 | 56.41 | +6.27 [3.53, 9.08] | −1.37 [−4.28, 1.04] |

- **Rule outcome: HOLDS.** 9-run mean +8.34, every CI > 0. Hierarchical CI [6.06, 11.28].
- Strongest of three controls per run (main table): exact-step is strongest on Dhaka s0 and Chittagong s0; mean pseudo-label increment +3.19 (Dhaka +5.78, Punjab +2.51, Chittagong +1.27), CI > 0 in 6/9; hierarchical CI [1.26, 5.31]. Source-relative hierarchical CI unchanged [7.26, 11.58].
- Source-only control instability: Chittagong s1 is 41.75 (exact-step), 57.07 (15 ep), 62.51 (16 ep).
- Rajshahi nano exact-step (logs/cell_bootstrap_raj_es.log): control_sc_es 66.50 / 65.19 / 70.73; fix_sc − control_sc_es +2.54 [−0.00, 5.15], +3.83 [1.18, 6.24], +0.74 [−1.26, 3.65]; mean +2.37. Smaller than the main regions (Rajshahi has the strongest source transfer).

## Exact-step replacement draws, Chittagong (rules.md; logs/cell_bootstrap_esd.log)

| Seed | draw 0 | draw 1 | draw 2 | mean gain |
| --- | --- | --- | --- | --- |
| s0 control | 58.29 | 53.74 | 58.04 | |
| s0 fix_sc − control | +7.10 [3.92, 10.55] | +11.64 [8.79, 14.92] | +7.35 [4.51, 10.27] | +8.70 |
| s1 control | 41.75 | 57.93 | 58.28 | |
| s1 fix_sc − control | +19.26 [15.18, 22.86] | +3.09 [−0.72, 7.24] | +2.73 [0.02, 5.68] | +8.36 |
| s2 control | 56.41 | 59.06 | 60.37 | |
| s2 fix_sc − control | +6.27 [3.74, 9.19] | +3.63 [0.65, 6.82] | +2.32 [−0.92, 5.44] | +4.07 |

- **Rule outcome: NOT ROBUST TO THE DRAW.** All 9 gains positive, but 2 CIs include 0 (s1 d1, s2 d2). Chittagong mean over 9 pairs +7.04.
- s1 draw 0 (41.75) is an outlier draw. 9-run exact-step mean with each Chittagong seed averaged over draws: +7.06 (registered single-draw result +8.34 stands as registered).
- Draw-0 CIs differ slightly from logs/cell_bootstrap_es.log (different rng stream position); point estimates identical.

## Exact-step control, Rajshahi YOLO11m (rules.md "Exact-step control, Rajshahi YOLO11m"): NOT MET

Kaggle rerun (`kaggle/out_raj11m_es`); source/control_sc/fix_sc reproduced the confirmation run exactly (71.49/71.01/74.99, 71.87/70.88/76.91, 72.72/68.46/74.46). control_sc_es: 73.65, 71.06, 71.11. Log: `logs/cell_bootstrap_raj11m_es.log`.

| seed | fix_sc − control_sc_es | control_sc_es − control_sc |
|---|---|---|
| 0 | +1.35 [−0.76, 4.17] | +2.64 [−0.63, 5.45] |
| 1 | +5.85 [3.13, 8.18] | +0.18 [−3.23, 3.52] |
| 2 | +3.35 [0.95, 6.15] | +2.65 [−1.94, 6.91] |

Mean +3.52 ≥ 3.0, but seed 0's CI includes 0 → rule not met; the YOLO11m gain is not attributed to the pseudo-labels.

## C3 run 3: ConfMix seeds 1–2, fixed 15-epoch budget (rules.md "C3 run 3"; logs/c3_bootstrap_r3.log)

CA HBB mAP50 on T; seed 0 from runs 1+2. Source UP-val: s0 52.74, s1 74.84, s2 74.46 (same config and code; seed 0's source training was simply weaker, recall 0.38 vs 0.53 at the last epoch).

| Region | seed | source | control_sc_hbb | ours_hbb | confmix | ours − confmix |
|---|---|---|---|---|---|---|
| Dhaka | 0 | 21.31 | 23.86 | 17.92 | 10.08 | +7.84 [6.00, 9.93] |
| Dhaka | 1 | 61.78 | 65.14 | 68.91 | 26.89 | +42.02 [36.54, 47.56] |
| Dhaka | 2 | 62.47 | 62.45 | 70.44 | 32.80 | +37.64 [32.87, 43.15] |
| Punjab | 0 | 22.40 | 28.60 | 29.95 | 34.03 | −4.08 [−5.44, −2.49] |
| Punjab | 1 | 50.37 | 57.66 | 54.21 | 59.28 | −5.07 [−6.80, −3.54] |
| Punjab | 2 | 46.83 | 39.01 | 57.12 | 57.28 | −0.16 [−1.62, 1.22] |
| Chittagong | 0 | 9.88 | 11.22 | 12.39 | 3.32 | +9.07 [6.43, 12.15] |
| Chittagong | 1 | 52.20 | 63.74 | 57.70 | 32.19 | +25.51 [20.24, 30.45] |
| Chittagong | 2 | 48.08 | 57.47 | 61.72 | 42.52 | +19.20 [12.56, 24.47] |

Rule: Dhaka **beats** (3/3 CIs > 0, mean +29.2), Chittagong **beats** (3/3, mean +17.9), Punjab **mixed** (two CIs < 0, one includes 0; mean −3.1).
- ConfMix is below source in 6/6 Dhaka/Chittagong runs (−5.6 to −34.9; one CI touches 0) and above source in 3/3 Punjab runs (+8.9 to +11.6). Ours is above source in 8/9 (Dhaka s0 is the exception).
- ours_hbb vs control_sc_hbb is mixed in this track (Punjab s1, Chittagong s1, Dhaka s0 below).
