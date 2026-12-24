# Rescue model experiment: checks before training

Rules: DECISIONS.md, section "2026-12-24: rescue model experiment". Every definition is in
aerial/next_checks.py and aerial/build_next.py. They were committed in a4c1ed6, before any check was computed.
All of these use saved detections and images only, on the CPU. Nothing comes from POP.

| # | Rule | Result | Verdict |
|---|------|--------|---------|
| 1 | thermal_v2 vs thermal_v1, tile320 person AP50, per WiSARD session and AIResQ date with >= 30 people; stop if v2 is lower in more than half of the groups | v2 lower in 3 of 11 groups (WiSARD 210327 Airfield FLIR 0.386 -> 0.357; AIResQ 2024-05-28 0.475 -> 0.414, 2024-07-22 0.344 -> 0.279) | **pass**: go on |
| 2 | Warm-spot extent: swap WiSARD and RGBTDronePerson if WiSARD differs from HIT-UAV by > 20 pts and RGBTDronePerson does not | median width / height fill: HIT-UAV 71.4 / 76.2 %, WiSARD 70.6 / 75.0 %, RGBTDronePerson 58.3 / 62.5 % (3,000 boxes each, seed 0) | **no swap** |
| 3 | Near copies of MONET or AIResQ removed from the added training images | Two-step test since 2026-12-24 (DECISIONS.md addition, part B): 8x8 dHash <= 4 bits, then high-pass correlation >= 0.4741 (calibrated: keeps 99.0% of altered copies). Counts: build_report.json, near_copies | applied; see part B below |
| 4 | Merge by size (whole-frame boxes >= 16 px + tile320 boxes < 16 px) only if it beats tile320 by >= 0.02 AP50 for hituav_only on MONET | MONET 0.4289 -> 0.4152 (-0.014); AIResQ -0.032 and WiSARD -0.004 (reported only) | **not adopted**: plain tile320 stays |
| 5 | 500-step speed test; drop both ablations if one image takes > 0.25 s | needs the GPU; it is the first step of scripts/next_queue.sh | pending |

Part A (2026-12-24), WiSARD empty labels: all 30 labelled folders with empty label files were checked: count.txt,
detector shares (a2_empty_dets.json) and 20 evenly spaced empty-label frames each (a3_empty_sheets/). The rule was
fixed before looking: drop a folder's empty-label frames if 2 or more show a clear person. That applies to:
- Baker_Enterprise_IR_2: 18/20
- Baker_Enterprise_IR_1: 9/20
- FHL_0404: 6/20
- Carnation_Enterprise_0024: 3/4
Frames with boxes, one sheet per site (a4_boxed_sheets/), for missed people. Report only: Airfield 2, Baker 2
(plus 4 with an unboxed warm blob), FHL 1, MtErie 1, Carnation and Karen 0.
Sensitivity only: a5_wisard_sensitivity.json.

Part B (2026-12-24), near copies: b_nearcopy_calibration.json. The 8x8 rule alone flagged 3,064 WiSARD frames
against MONET, all false matches. With the confirmation step, 192 remain.

Files: a2_empty_dets.json, a3_empty_sheets/, a4_boxed_sheets/, a5_wisard_sensitivity.json,
b_nearcopy_calibration.json, check1.json, check2.json, check4.json, build_report.json (counts per run, site and source, empty
share, near copies), sheet_<run>.jpg (16 augmented training samples per run type, drawn with seed 0).
