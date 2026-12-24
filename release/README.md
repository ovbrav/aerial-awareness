---
license: apache-2.0
library_name: rfdetr
pipeline_tag: object-detection
tags:
  - thermal
  - infrared
  - search-and-rescue
  - drone
  - person-detection
  - rf-detr
datasets:
  - HIT-UAV
---

# Thermal person detector for drone search and rescue (RF-DETR Large)

Finds people and vehicles in thermal (infrared) images taken from a drone, so a search team can check a
short list of places instead of hours of video. It is a helper for a human reviewer: **on outside search
footage it misses most people at a low false-alarm setting**, so an empty result never means an area is clear.

It is the deployed model (`hituav_only`) of
[github.com/ovbrav/aerial-awareness](https://github.com/ovbrav/aerial-awareness), which adds zoomed tiling,
alarms grouped by place on the ground, and multi-drone search planning.

* **File:** `aerial-awareness-rfdetr-large.pth` (136.6 MB, inference only, no optimizer state)
* **sha256:** `34fed7e71ababb7fb18aca00509edd8264897eff747653f5c05c8fe8d185d9fd`
* **Architecture:** RF-DETR Large, input resolution 896
* **Started from:** the public COCO-pretrained RF-DETR Large checkpoint (Apache-2.0)
* **Trained on:** the official HIT-UAV training split only: 2,029 thermal images with 8,533 labelled people,
  taken from 60 to 130 m. Its 290 validation images picked the best epoch. No other drone data.
* **Classes that work:** `person`, `bicycle`, `car`, `other_vehicle`. The class list also has `motorcycle`,
  `van`, `truck`, `bus` and `animal`, but this model saw no examples of them: ignore those labels.

## Results

Person AP50 (average precision at 50% box overlap; 1.0 is perfect), with 95% intervals from resampling groups of related frames, not single images. AIResQ covers only a few recording dates, so its interval is rough.

| Test | Person AP50 | How to read it |
|---|---|---|
| **AIResQ**, footage collected with rescue organizations in missions and exercises (1,988 frames) | **0.449** [0.350, 0.630] tiled; 0.310 [0.157, 0.520] whole frame | Never trained on |
| **WiSARD**, forest, snow and night flights in Washington (4,833 frames) | **0.362** [0.253, 0.487] tiled; 0.427 [0.324, 0.540] whole frame | Never trained on; not real rescue footage. Some people in it are not labelled, so the scores are probably a little low |
| HIT-UAV official test split (579 images) | 0.951 [0.920, 0.965] whole frame | **Optimistic:** test images come from the same flights as training images |

* **At 1 false box per 10 frames**, the tiled model finds about 1 person in 4 on AIResQ (0.25) and 1 in 5 on
  WiSARD (0.20). Those thresholds were set on each test set.
* **Not a blind test.** The model and the tile size were chosen on a separate set (MONET) and written down before the
  final AIResQ and WiSARD run, but this model had already been scored on both the day before.
* **Same recipe, new days.** Three sister models trained with whole HIT-UAV capture days held out score 0.842
  [0.785, 0.880] pooled (0.937, 0.769 and 0.575 per fold, plain average 0.760). That is the fairest HIT-UAV number for the method, but it
  is not a score of this file, which trained on images from every capture day. Testing on
  unseen flights, days or places is not new; earlier work is cited in the repo's README.

Every number, including the false-alarm rates, is in the repo's
[results](https://github.com/ovbrav/aerial-awareness/blob/main/results/HEADLINE.md).

## Use

```bash
pip install rfdetr==1.13.1 huggingface_hub
```

```python
from huggingface_hub import hf_hub_download
from rfdetr import RFDETRLarge

weights = hf_hub_download("ovbrav/aerial-awareness", "aerial-awareness-rfdetr-large.pth")
model = RFDETRLarge(pretrain_weights=weights, resolution=896, num_classes=9)
found = model.predict("thermal_frame.jpg", threshold=0.57)
people = found[found.class_id == 0]  # 0 = person
print(people.xyxy, people.confidence)
```

If you download the file by hand, give its path with a folder (`./aerial-awareness-rfdetr-large.pth`):
`rfdetr` looks for a bare file name in its own cache folder.

**Small people:** the tiled scores above also run the model on overlapping 320-pixel zoomed crops. From a clone of the
GitHub repo:

```python
from PIL import Image
from aerial.evaluate import predict

boxes, scores, classes = predict(model, Image.open("thermal_frame.jpg").convert("RGB"), 0.57, 320)
```

**Threshold:** 0.57 gave 1 false box per 10 frames on MONET, and 0.22 gave 1 per 2 frames, both with tiles. On
AIResQ and WiSARD the same rate needed about 0.75 and 0.78, so expect more false boxes at 0.57 on footage like that, and
set the threshold on your own. Hot objects must be bright in the image (white-hot).

## Intended use and limits

* **For:** search and rescue, wildlife and disaster research, and work on thermal aerial detection, with a person
  checking every detection.
* **Not made or tested for:** following or identifying a person, watching crowds, protests or borders, targeting, or
  any action taken without human review. Please do not use it for these.
* **Expect misses** on people under about 10 pixels tall, under trees, seen from the side at close range, or when the
  ground is as warm as a person. **Expect false alarms** on warm rocks and animals.

## License

* **These weights: Apache-2.0** (see `LICENSE`). Any use is allowed, including commercial. Keep the `NOTICE` file, which
  credits RF-DETR and HIT-UAV, when you pass the weights on.
* **Base model:** RF-DETR Large by Roboflow, Apache-2.0.
* **Training data:** HIT-UAV, CC BY 4.0 in its GitHub repo and CC0 on its Zenodo record. No images are included here.
* **Code in the GitHub repo:** MIT.
* AIResQ, WiSARD and MONET were used only for testing or choosing settings, never for training.

## Cite

* **HIT-UAV:** Suo et al., "HIT-UAV: A high-altitude infrared thermal dataset for Unmanned Aerial Vehicle-based object
  detection", [Scientific Data 10, 227 (2023)](https://doi.org/10.1038/s41597-023-02066-6)
* **RF-DETR:** [github.com/roboflow/rf-detr](https://github.com/roboflow/rf-detr)
