# Aerial Awareness

**Finding people in thermal drone footage for search and rescue**, with honest numbers: accuracy on
data the model never trained on, recall at a fixed false-alarm rate, and a filter that stops hot rocks
and warm bushes from raising alarms.

> Work in progress. Training is running; results tables fill in as runs finish.

## What it does

- **Detects people, animals and vehicles** in thermal (and colour) drone imagery with one RF-DETR
  Large model (Apache-2.0), trained on a Mac Studio.
- **Zoomed tiling** for people only 5-10 pixels tall: each frame is also scored as overlapping
  2x-zoom tiles, and the boxes are merged.
- **Alarms are places, not track ids:** BoT-SORT with camera-motion compensation steadies boxes inside
  one drone's video; an alarm needs 8 hits in 12 frames, and tracks near an existing alarm join it.
- **Multi-drone search** (`aerial/search`): a Koester lost-person prior, three drones on one shared
  probability map, lawnmower / spiral / greedy planners, detections turned into map positions,
  DBSCAN fusion across drones, two-look confirmation with automatic revisits, and a review queue
  where a person confirms, dismisses or re-checks each place.
- **Field metrics, not just mAP:** person recall at 0.1 and 0.01 false alarms per image, recall by
  person size, false alarms per 1,000 video frames.

## Design rule: search places, never follow people

This project finds people who are lost; it never targets or follows anyone. The rule is in the code:
no appearance re-identification is computed or stored (BoT-SORT runs with ReID off), tracks live only
inside one drone's video to steady boxes, every alarm is keyed to a position on the map, no drone is
ever given a moving target, and a confirmed place is handed to a human team while the drones keep
searching. Crowd views show dots only.

## Multi-drone search demo

```bash
PY=~/datasets/aerial-awareness/.venv-track/bin/python
$PY -m aerial.search.prior                       # ring check against the published Koester radii
$PY -m aerial.search.benchmark --runs 50         # planner race -> web/search/planner_race.png
$PY -m aerial.search.run_demo --drones 3 --planner greedy   # one search -> web/search (review-queue map)
$PY -m pytest tests                              # georeferencing: under 2 m at 3 altitudes, 2 pitches
```

- **Prior:** a log-normal fitted to Koester's temperate-mountain rings (25/50/75/95 % of finds within
  1.1/3.1/5.8/18.3 km, as published by SAREnv), converted to per-cell density by dividing by 2πr,
  then weighted by terrain (trails, drainages and fields up, water down). The map reproduces the
  rings (23/55/75/96 %); the per-cell formula in SAREnv's export code, without the 2πr step, puts
  only 3/16/34/76 % inside them.
- **Sensor (fast mode):** a person in the footprint is seen with probability recall × canopy
  visibility per look; random blips and steady decoys (warm rocks, animals) are modelled separately,
  because two-look voting removes the first kind and only a classifier or a person removes the second.
- **Fusion:** detections from all drones are clustered within 12 m; a place is confirmed after two
  looks from two drones or from one drone 30+ s apart. Candidates trigger a revisit by the nearest drone.

## Results (filling in)

| Test | What it measures | Published baseline | This project |
|---|---|---|---|
| HIT-UAV official test, persons only | Same split and class set as the best published number | 0.936 mAP50 / 0.514 mAP50-95 (YOLOv8-s, 640) | pending |
| HIT-UAV official test, all four classes | Person, car, bicycle, other vehicle | 0.88-0.89 mAP50 | pending |
| HIT-UAV held out by capture day (3 folds) | The official split puts test frames next to training frames from the same flights; whole days held out is the honest number | about 0.50 mAP50 (YOLO26s, Devguru repo) | pending |
| Thermal test, near-copies of training removed | Honest generalisation | n/a | pending |
| BIRDSAI humans, model trained on HIT-UAV only | Outside data: another country, camera and altitude | n/a | pending |
| BIRDSAI videos, raw vs persistence-confirmed | False alarms per 1,000 frames | n/a | pending |
| BIRDSAI animals called "person" | The search-and-rescue failure that matters | n/a | pending |
| Demo clip (BIRDSAI 371, 400 frames, 8 people) | Alarms an operator sees | n/a | 2 alarm areas, 8 of 8 people found within 5 s (interim model, epoch 17) |

The mixed validation mAP while training averages thermal and colour traffic data, so it is not comparable with any published number; every result above is scored per dataset.

## Models

| Model | Data | License of the weights |
|---|---|---|
| `thermal_v1` (headline) | HIT-UAV + every 10th BIRDSAI frame, thermal only, 896 px | Any use, with dataset credit |
| `hituav_fold{A,B,C}` | HIT-UAV minus the held-out days | Any use; exist for the honest score |
| `hituav_only` | HIT-UAV | Any use; exists for the outside test |
| `core_v1` | + VisDrone (traffic, colour) | Non-commercial only |

All sources, licenses and split rules: [DATASETS.md](DATASETS.md).

## Reproduce

```bash
python -m aerial.build_core            # merge datasets, leak-check test sets
python -m aerial.add_official_tests    # unfiltered HIT-UAV test split
python -m aerial.build_thermal         # thermal_v1 and the date-held-out folds
python -m aerial.train_core --data ~/datasets/aerial-awareness/coco/thermal_v1 --name thermal_v1 \
  --resolution 896 --batch 2 --grad-accum 8 --epochs 60 --patience 10 --scheduler cosine \
  --multi-scale off --skip-best 2 --clear-cache-every 200       # MPS: fixed shapes + cache clearing
python -m aerial.replay --weights MODEL.pth                     # demo mission for web/index.html
python -m aerial.alarms web/missions/birdsai-371-0              # BoT-SORT + alarm layer (needs `trackers`)
python -m aerial.evaluate --weights MODEL.pth --split test_hituav_official --tile 352
python -m aerial.persistence --weights MODEL.pth
```

## Later modules (after the thermal search and rescue module is polished)

Wildlife counts, traffic and parking from the air, disaster damage from satellite imagery (xBD,
CaBuAr), flight-data context from ADS-B, multi-drone search planning that uses this detector's
measured recall at each altitude, and an "ask the sky" question layer on a local model. People are
counted as dots, never identified, and nothing here targets or follows specific individuals.
