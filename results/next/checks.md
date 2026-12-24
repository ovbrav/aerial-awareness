# Rescue model experiment: checks before training

Rules: DECISIONS.md, section "2026-12-24: rescue model experiment". Every definition is in
aerial/next_checks.py and aerial/build_next.py. They were committed in a4c1ed6, before any check was computed.
All of these use saved detections and images only, on the CPU. Nothing comes from POP.

| # | Rule | Result | Verdict |
|---|------|--------|---------|
| 1 | thermal_v2 vs thermal_v1, tile320 person AP50, per WiSARD session and AIResQ date with >= 30 people; stop if v2 is lower in more than half of the groups | v2 lower in 3 of 11 groups (WiSARD 210327 Airfield FLIR 0.386 -> 0.357; AIResQ 2024-05-28 0.475 -> 0.414, 2024-07-22 0.344 -> 0.279) | **pass**: go on |
| 2 | Warm-spot extent: swap WiSARD and RGBTDronePerson if WiSARD differs from HIT-UAV by > 20 pts and RGBTDronePerson does not | median width / height fill: HIT-UAV 71.4 / 76.2 %, WiSARD 70.6 / 75.0 %, RGBTDronePerson 58.3 / 62.5 % (3,000 boxes each, seed 0) | **no swap** |
| 3 | Near copies of MONET or AIResQ removed from the added training images | 8x8 dHash <= 4 bits: 3,080 of 24,084 WiSARD frames removed (3,064 matched MONET, 16 AIResQ) and 26 of 4,900 RGBTDronePerson. Against HIT-UAV valid/test (reported only): 1,051 WiSARD, 10 RGBTDronePerson | applied as written; see the note below |
| 4 | Merge by size (whole-frame boxes >= 16 px + tile320 boxes < 16 px) only if it beats tile320 by >= 0.02 AP50 for hituav_only on MONET | MONET 0.4289 -> 0.4152 (-0.014); AIResQ -0.032 and WiSARD -0.004 (reported only) | **not adopted**: plain tile320 stays |
| 5 | 500-step speed test; drop both ablations if one image takes > 0.25 s | needs the GPU; it is the first step of scripts/next_queue.sh | pending |

Note on check 3: the pairs I looked at are different scenes (a flat field next to a MONET rooftop, trees
next to a MONET road). On low-contrast thermal frames the 8x8 hash is nearly a constant gradient pattern,
so many unrelated frames fall within 4 bits. The removals land mostly on Carnation FLIR (all 183 frames of
IR_1, 156-406 of each other FLIR folder) and on Baker FLIR_IR_2 and Baker Enterprise_IR_2. Each site still
gets its full share, but Carnation's frames come from fewer of its folders. I have not changed the rule;
that is for the reviewer.

Files: check1.json, check2.json, check4.json, build_report.json (counts per run, site and source, empty
share, near copies), sheet_<run>.jpg (16 augmented training samples per run type, drawn with seed 0).
