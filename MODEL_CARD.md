---
license: other  # deployed weights: any use with HIT-UAV credit; thermal_v1 and thermal_v2: non-commercial; code: MIT
base_model: RF-DETR Large (Roboflow, Apache-2.0)
datasets:
  - HIT-UAV (CC BY 4.0 in its GitHub repo; CC0 on its Zenodo record)
pipeline_tag: object-detection
tags: [thermal, search-and-rescue, drone, person-detection]
---

# Thermal person detector for drone search and rescue (`hituav_only`)

The deployed model of this project. It finds people and vehicles in thermal (long-wave infrared) drone images so that
a search team can check a short list of places instead of hours of video. It was chosen on the MONET stand-in set on
2026-12-14. Two earlier models, `thermal_v1` and `thermal_v2`, are kept for comparison and described below.

## Intended use

- **For:** wilderness and disaster search and rescue, wildlife counts, and research on thermal aerial
  detection. Every alarm goes to a person who confirms or dismisses it; the model never acts alone.
- **How it is meant to run:** detections are merged into **places on the ground**, and a place
  becomes an alarm only after it is seen in several frames (see `aerial/alarms.py` and
  `aerial/search/fusion.py`).

## Out of scope (will not be supported)

- Following, re-identifying or tracking a specific person over time. The code keeps no identity:
  there is no re-identification model, and alarms are keyed to places, not track ids.
- Crowd monitoring, protest or border surveillance, and targeting of any kind.
- Any use where a detection triggers an action without a human review.

## Training data

| Data | What | License | Used for |
|---|---|---|---|
| HIT-UAV | 2,898 thermal images from 60-130 m, persons and vehicles; official split 2,029 train / 290 validation / 579 test | CC BY 4.0 (GitHub repo LICENSE); CC0 on its Zenodo record | training (train split), picking the best epoch (validation split) and testing (test split) |

Fine-tuned from the public RF-DETR Large checkpoint at 896 px. No other drone data was used.

**Comparison models.** `thermal_v1` adds every 10th BIRDSAI training frame (CDLA-Permissive 1.0) and was fine-tuned
from this project's mixed model `core_v1`, whose training included VisDrone (colour traffic images, research and
non-commercial use). `thermal_v2` was fine-tuned from `thermal_v1`. Both therefore carry VisDrone's **non-commercial**
limit. The deployed model does not.

## Evaluation

Reported in `results/HEADLINE.md`, built by `python -m aerial.report`:

1. **Headline:** HIT-UAV with whole capture days held out (three folds), person AP50 with a 95%
   interval from resampling groups of frames that share a date, day or night, altitude and camera angle
   (264 groups, not separate flights, so the interval is probably too narrow). Per fold: 0.937, 0.769 and
   0.575, plain average 0.760.
2. **Optimistic, for comparison only:** the official HIT-UAV split, whose test frames come from the
   same flights as training frames. Published comparison: YOLOv8-s 0.937 person AP50 (arXiv
   2611.11735, Table XIII); the HIT-UAV paper's own best is YOLOv4, 89.88% person AP and 84.75%
   four-class mAP50 (arXiv 2204.03245, Table 4).
3. **Search-and-rescue numbers:** detection per look by altitude, person size and day/night; false
   alarms per km² of imaged ground; animals called "person".
4. **Outside search footage, never trained on (AIResQ and WiSARD):** person AP50 with 320 px tiles, AIResQ 0.449 [0.350, 0.630] and WiSARD
   0.362 [0.253, 0.487]; on whole frames 0.310 and 0.427. Settings were frozen before the final run, but earlier scores
   on both sets had been seen (see the README note), so this is a stress test, not a blind test.
   The WiSARD interval resamples its flight folders. The AIResQ interval resamples 10 groups
   (camera or file-name date, plus hour), and about 94% of its labelled people come from two dates (2024-06-12 and
   2024-07-22). It covers a few recording dates, so it cannot show how much new places vary. The 352 px tile and
   `core_v1` rows in `results/HEADLINE.md` still use an older grouping (18 groups, 12 of them single images).

## Known limits

- Trained on scenes from one university campus; canopy, thermal crossover (ground as warm as a person around
  dusk and dawn) and hot rocks are the expected failures.
- People under about 10 pixels tall are found much less often; fly lower or use the tiled mode.
- Results are per frame. In the field, the alarm layer's several-look rule changes both misses and
  false alarms, and its numbers are reported separately.

## Licenses of the parts

| Part | License |
|---|---|
| This repository's code | MIT (LICENSE) |
| RF-DETR Large (base model) | Apache-2.0 (Nano to Large only; other sizes use a different license and are not used) |
| Roboflow `trackers` (BoT-SORT) | Apache-2.0. Ultralytics (AGPL-3.0) is not used |
| HIT-UAV | see Training data |
| adsb.lol flight data (separate flight layer) | ODbL 1.0 |

## Export and dual use

The code, weights and write-up are published openly. Under 15 CFR 734.7 published information and
software are not subject to the EAR; nothing here comes from a defense contract. This is a statement
of intent and of the rule this project follows, not a formal classification or legal advice. The
intended use is search and rescue; the out-of-scope list above is part of the release.

## Citation

Please cite HIT-UAV (Suo et al., Scientific Data 2023) and RF-DETR
(Roboflow) alongside this repository.
