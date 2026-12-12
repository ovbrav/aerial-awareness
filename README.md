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
- **Track persistence:** an alarm needs hits in 3 of the last 5 frames, which removes one-frame
  false alarms from sun-heated rocks and branches.
- **Field metrics, not just mAP:** person recall at 0.1 and 0.01 false alarms per image, recall by
  person size, false alarms per 1,000 video frames.

## Results (filling in)

| Test | What it measures | Published baseline | This project |
|---|---|---|---|
| HIT-UAV official test, persons | Same split papers use | 0.936 mAP50 / 0.517 mAP50-95 (YOLOv8-s) | pending |
| Thermal test, near-copies of training removed | Honest generalisation | n/a | pending |
| BIRDSAI humans, model trained on HIT-UAV only | Outside data: another country, camera and altitude | n/a | pending |
| BIRDSAI videos, raw vs persistence-confirmed | False alarms per 1,000 frames | n/a | pending |

## Models

| Model | Data | License of the weights |
|---|---|---|
| `core_v1_tierA` (headline) | HIT-UAV + BIRDSAI, thermal only | Any use, with dataset credit |
| `hituav_only` | HIT-UAV | Any use; exists for the outside test |
| `core_v1` | + VisDrone (traffic, colour) | Non-commercial only |

All sources, licenses and split rules: [DATASETS.md](DATASETS.md).

## Reproduce

```bash
python -m aerial.build_core            # merge datasets, leak-check test sets
python -m aerial.add_official_tests    # unfiltered HIT-UAV test split
python -m aerial.train_core --data ~/datasets/aerial-awareness/coco/core_v1_tierA --name core_v1_tierA
python -m aerial.evaluate --weights MODEL.pth --split test_hituav_official --tile 352
python -m aerial.persistence --weights MODEL.pth
```

## Later modules (after the thermal search and rescue module is polished)

Wildlife counts, traffic and parking from the air, disaster damage from satellite imagery (xBD,
CaBuAr), flight-data context from ADS-B, multi-drone search planning that uses this detector's
measured recall at each altitude, and an "ask the sky" question layer on a local model. People are
counted as dots, never identified, and nothing here targets or follows specific individuals.
