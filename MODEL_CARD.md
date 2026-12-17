---
license: other  # research use until the HIT-UAV-only fold weights are released; code is MIT
base_model: RF-DETR Large (Roboflow, Apache-2.0)
datasets:
  - HIT-UAV (Zenodo record, "Other (Open)"; description adds CC0)
  - BIRDSAI (CDLA-Permissive 1.0)
pipeline_tag: object-detection
tags: [thermal, search-and-rescue, drone, person-detection]
---

# Thermal person detector for drone search and rescue (`thermal_v1`)

> **Update 2026-12-14:** the deployed model is now `hituav_only` (HIT-UAV training data only),
> chosen on the MONET stand-in set before the rescue-footage tests. This card documents `thermal_v1`,
> which is kept for comparison. Final scores for all models are in the README.

The first main model of this project. It finds people, animals and vehicles in thermal (long-wave infrared)
drone images so that a search team can check a short list of places instead of hours of video.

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
| HIT-UAV | 2,898 thermal images from 60-130 m over a university campus, persons and vehicles | Zenodo "Other (Open)", description adds CC0 | training (official train split) and testing |
| BIRDSAI | thermal video from African conservation flights, humans and animals | CDLA-Permissive 1.0 | training (every 10th training frame) and testing |

Fine-tuned from this project's mixed model `core_v1`, whose training also included VisDrone (colour
traffic images, CC BY-NC-SA 3.0). Because of that the released thermal weights are marked
**research use** until the date-fold models (trained from the public RF-DETR checkpoint on HIT-UAV
only, no VisDrone) are published; those carry no non-commercial question. The mixed `core_v1` model
is a documented experiment and is not released as a main model.

## Evaluation

Reported in `results/HEADLINE.md`, built by `python -m aerial.report`:

1. **Headline:** HIT-UAV with whole capture days held out (three folds), person AP50 with a 95%
   interval from resampling whole flights.
2. **Optimistic, for comparison only:** the official HIT-UAV split, whose test frames come from the
   same flights as training frames. Published comparison: YOLOv8-s 0.937 person AP50 (arXiv
   2611.11735, Table XIII); the HIT-UAV paper's own best is YOLOv4, 89.88% person AP and 84.75%
   four-class mAP50 (arXiv 2204.03245, Table 4).
3. **Search-and-rescue numbers:** detection per look by altitude, person size and day/night; false
   alarms per km² of imaged ground; animals called "person".
4. **Real rescue footage, never trained on (one frozen run):** person AP50 with 320 px tiles,
   AIResQ 0.342 [0.179, 0.471] and WiSARD 0.387 [0.289, 0.477] for this model; the deployed
   `hituav_only` scores 0.449 and 0.362. Expect a large drop from the HIT-UAV numbers in forest,
   snow or fog.

## Known limits

- Trained on campus and savanna scenes; canopy, thermal crossover (ground as warm as a person around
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
| HIT-UAV / BIRDSAI | see Training data |
| adsb.lol flight data (separate flight layer) | ODbL 1.0 |

## Export and dual use

The code, weights and write-up are published openly. Under 15 CFR 734.7 published information and
software are not subject to the EAR; nothing here comes from a defense contract. This is a statement
of intent and of the rule this project follows, not a formal classification or legal advice. The
intended use is search and rescue; the out-of-scope list above is part of the release.

## Citation

Please cite HIT-UAV (Suo et al., Scientific Data 2023), BIRDSAI (Bondi et al., WACV 2020) and RF-DETR
(Roboflow) alongside this repository.
