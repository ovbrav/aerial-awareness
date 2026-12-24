# Aerial Awareness

**An open thermal search-and-rescue toolkit: it finds people in drone video, merges alarms by place
on the ground, and plans where three drones look next.** A person reviews every alarm, and the
project never follows or identifies anyone.

I set the goals and direct the work; AI coding agents write most of the code.

<p align="center"><img src="docs/demo.gif" width="360" alt="Raw night thermal footage, then the detector's view: each person found becomes a glowing node, then the headline scores"></p>
<p align="center"><sub>Real night footage from the BIRDSAI test split, which was kept out of training (CDLA-Permissive). Full-quality video: <a href="docs/demo_video_pro.mp4">docs/demo_video_pro.mp4</a></sub></p>

### How well, on what data

| Test | Person AP50 [95% interval] | What it means |
|---|---|---|
| **HIT-UAV, whole capture days held out (3 folds)** | **0.842 [0.785, 0.880]** pooled, whole frames; per fold 0.937 / 0.769 / 0.575 | The honest number: no test day was seen in training (HIT-UAV-only model per fold, 2,898 test frames, resampled in 264 groups that share a date, day or night, altitude and camera angle; these are not separate flights, so the interval is probably too narrow). The plain average of the three folds is 0.760, lower than the pooled score because fold A holds 6,641 of the 12,312 people. It swings a lot with which days are held out, and the pooled interval does not show that spread. HIT-UAV was filmed on one campus, so these folds test new days, not new places. Compare it with the whole-frame scores below (0.310 and 0.427). On 320 px tiles the same folds score 0.836 [0.783, 0.876] pooled (0.930 / 0.773 / 0.566), the match for the tiled 0.449 and 0.362 below; that was an after-the-fact check, not a new headline ([results](results/folds/pooled-tile320.bootstrap.json)). Testing on unseen flights, days or places is not new: [Büttner and Pinzer 2026](https://arxiv.org/abs/2612.32479) split by recording sequence and compare detectors at equal false alarms per ground area, [SkySplit-UAV, Ouyang et al. 2026](https://iopscience.iop.org/article/10.1088/1742-6596/3357/1/012066) finds that training on frames from the test flight raises AP50 by 28 to 42 points on three HIT-UAV flights, [Bozuçurum et al., IEEE Access 2026](https://doi.org/10.1109/ACCESS.2026.3758996) splits WiSARD by location and then tests on HIT-UAV and BIRDSAI without retraining, a Nov 2026 preprint holds out inferred HIT-UAV recording blocks ([arXiv 2611.20127](https://arxiv.org/abs/2611.20127)) and a public project holds out capture dates ([thermal-uav-detection](https://github.com/Devguru-codes/thermal-uav-detection), person AP50 averaging 0.800 over its folds). Their folds, models and training data differ, so the numbers are not directly comparable. What this project adds is a specific measurement, not a new kind of test: person AP50 for one training recipe (HIT-UAV only; three fold models plus the released model) on held-out days and then on two outside search-and-rescue sets |
| **Footage from rescue organizations' missions and exercises, never trained on (AIResQ, 1,988 frames)** | **0.449 [0.350, 0.630]** (320 px tiles); 0.310 on whole frames | Settings frozen on a separate stand-in set before this run, but not a blind test: see the note below the table. Tiling is a test-time choice; the whole-frame score (0.310, same model, scored 12-13 before the frozen run) is the closer match to the AIResQ paper, which does not tile. The benchmark files come in two sizes: 1,067 are 1280x1024 (Mavic 3T, and they look like 2x enlargements of a 640x512 sensor image) and 921 are 640x512, so a 320 px tile zooms in twice as far on the large ones. At 1 false box per 10 frames about 1 person in 4 is found (0.25). For scale: in the AIResQ paper ([Büttner et al., Scientific Data 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13338175/)), the best detector not trained on AIResQ scored 0.31 (RT-DETR trained on POP), and detectors trained on AIResQ itself 0.55. Its HIT-UAV-trained scores appear only in a chart (Fig. 7), read by eye as about 0.12 to 0.22. The paper does not give its input size or thresholds, so these are reference points, not a matched comparison. Our 0.310 is from our own scorer and equals the paper's 0.31 by coincidence |
| **Forest, snow and night, never trained on (WiSARD, 4,833 frames)** | **0.362 [0.253, 0.487]** (320 px tiles); 0.427 on whole frames | Same frozen run (tiles were chosen on the stand-in set and hurt here; the whole-frame score is from the earlier 12-13 evaluation of the same model). The only other score we found without WiSARD training is 0.087, from a 0.3 M-parameter model on a different 1,633-frame subset ([hae](https://github.com/sashapiscivca-svg/hae)); published scores for detectors trained on WiSARD use their own splits ([Bozuçurum et al., IEEE Access 2026](https://doi.org/10.1109/ACCESS.2026.3758996): 0.449 on frames with people and 0.224 on all frames of an unseen WiSARD location; [MicroSlicer](https://www.mdpi.com/2313-433X/12/11/544): 0.533, or 0.560 with slicing). None is a matched comparison, so treat this as a stress test. About 2 people in 10 found at 1 false box per 10 frames. Some WiSARD people are not labelled: in four folders, a spot check found clearly visible people in frames whose label file is empty, and finding them counts as a false alarm. Leaving out those 408 frames gives 0.387 tiled and 0.462 whole frame (a check made after the frozen run, not the headline), so the scores above are probably a little low |
| HIT-UAV official split (*optimistic*) | 0.951 [0.920, 0.965]; four classes 0.868 | Test frames come from the same flights as training frames. The deployed model was trained on HIT-UAV only (from the public RF-DETR checkpoint), the same data as the published numbers, but the random split leaks near-duplicate frames, so the day-held-out 0.842 is the headline. Published: YOLOv8-s 0.937 ([arXiv 2611.11735](https://arxiv.org/abs/2611.11735), Table XIII); the dataset paper's YOLOv4 89.88 % person, 84.75 % four classes ([arXiv 2204.03245](https://arxiv.org/abs/2204.03245), Table 4) |

**Not a blind test.** The rescue-footage rows are one run with the model and tile size chosen on MONET and committed
first. But this same model had already been scored on both rescue sets on 2026-12-13, a day before that choice (AIResQ
0.310 on whole frames and 0.447 with 352 px tiles), so those scores had been seen. MONET decided the choice, and the
final numbers differ little from the earlier ones, but treat them as a careful stress test, not as unseen data. No
rescue-footage frame was ever used for training.

Deployed model `hituav_only` (picked on the MONET stand-in set before the final rescue-footage run;
see [DECISIONS.md](DECISIONS.md)). Intervals are 95 %, from resampling groups of related frames (see [MODEL_CARD.md](MODEL_CARD.md)), not single images. On the official
split at 1 false box per 10 frames it finds 78 % of people per look, with 22 false alarms per km² of
ground imaged. That setting was picked on the test images. **With the threshold fixed beforehand on MONET** and 320 px
tiles, on held-out days it finds 83 % [78, 86] of people with 204 [144, 272] false alarms per km² (0.91 false boxes per
frame, about nine times the rate the threshold gave on MONET; the area is ground imaged, so overlapping frames and
repeated alarms each count, and the rate depends on camera angle and altitude): see [results/sar_ops_metrics.json](results/sar_ops_metrics.json). The deployed model was trained on one campus (HIT-UAV); two comparison models also used savanna
footage (BIRDSAI). A big drop on wilderness footage was expected; closing it is open work, not a claim.
The diagnosis behind that sentence (two thirds of AIResQ's people are under 16 px in the published files, which mix two image scales, and 92 % if the larger files are halved to the likely sensor size; WiSARD's misses
are oblique close-range views) and the fix list frozen before any rerun are in
[DECISIONS.md](DECISIONS.md).

Search-and-rescue numbers (detection per look by altitude and person size, false alarms per km² of
ground imaged, animals called "person") are built by `python -m aerial.report` into
[results/HEADLINE.md](results/HEADLINE.md). Simulation results are marked as simulation.

### Built here vs reused

- **Reused:** RF-DETR (detector, Apache-2.0), BoT-SORT via Roboflow `trackers` (Apache-2.0), the
  HIT-UAV and BIRDSAI datasets, Koester's lost-person distance rings (via SAREnv, MIT).
- **Built here:** the place-keyed alarm layer, the shared probability map with POA/POD updates, the
  planner comparison, two-look fusion across drones, the review queue, and the evaluation (date folds,
  grouped bootstrap, SAR metrics).

### Reproduce

Python 3.12 or newer. The scripts use zsh (built into macOS; on Ubuntu `sudo apt-get install zsh unzip`).

```bash
git clone https://github.com/ovbrav/aerial-awareness && cd aerial-awareness
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt  # or requirements-ci.txt, which is enough for `check`
scripts/reproduce.sh check       # tests (also run in CI)
scripts/reproduce.sh data        # download (~6 GB) and build the datasets in ~/datasets/aerial-awareness (AA_DATA= to move)
scripts/reproduce.sh headline    # train and score the date-held-out folds, then write results/HEADLINE.md
```

Model card, intended use and licenses: [MODEL_CARD.md](MODEL_CARD.md). Datasets: [DATASETS.md](DATASETS.md).

## What it does

- **Detects people, cars and bicycles** in thermal (and colour) drone imagery with one RF-DETR
  Large model (Apache-2.0), trained on a Mac Studio.
- **Zoomed tiling** for people only 5-10 pixels tall: each frame is also scored as overlapping
  2x-zoom tiles, and the boxes are merged.
- **Alarms are places, not track ids:** BoT-SORT with camera-motion compensation steadies boxes inside
  one drone's video; an alarm needs 8 hits in 12 frames, and tracks near an existing alarm join it.
- **Multi-drone search** (`aerial/search`): a Koester lost-person prior, three drones on one shared
  probability map, lawnmower / spiral / greedy planners, detections turned into map positions,
  DBSCAN fusion across drones, two-look confirmation with automatic revisits, and a review queue
  where a person confirms, dismisses or re-checks each place.
- **Unusual aircraft behaviour** (`aerial/adsb_unusual.py`, `web/flights.html`): one public ADS-B day
  checked for circling, loitering and held emergency codes, with routine work labelled instead of
  hidden, no aircraft identities, and precision measured by hand.
- **Field metrics, not just mAP:** person recall at 0.1 and 0.01 false alarms per image, detection
  per look by altitude and person size, false alarms per km² imaged, false alarms per 1,000 video
  frames, and 95% intervals from resampling groups of related frames.

## Design rule: search places, never follow people

This project finds people who are lost; it never targets or follows anyone. The rule is in the code:
no appearance re-identification is computed or stored (BoT-SORT runs with ReID off), tracks live only
inside one drone's video to steady boxes, every alarm is keyed to a position on the map, no drone is
ever given a moving target, and a confirmed place is handed to a human team while the drones keep
searching. Crowd views show dots only.

## Multi-drone search demo

```bash
# same environment as above; runs on a laptop CPU, no dataset or model needed
python -m aerial.search.prior                       # ring check against the published Koester radii
python -m aerial.search.benchmark --runs 50         # planner race, about 25 min -> web/search/planner_race.png
python -m aerial.search.run_demo --drones 3 --planner greedy   # one search -> web/search (review-queue map)
python -m pytest tests                              # georeferencing: under 2 m at 3 altitudes, 2 pitches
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

## Unusual aircraft behaviour layer

*A separate side project, frozen: linked here, not extended.* One day of worldwide aircraft tracks (adsb.lol, 2026-12-11, 74,187 aircraft) run through three
explainable checks. Every flag says why it fired.

| Check | Rule | Flags | No normal explanation |
|---|---|---|---|
| Circling | net 1,440 degrees of turning (left cancels right) within 25 minutes, above 300 ft (Advisory Circular's rule) | 4,827 | 96 |
| Loitering | stays within 5 km for 30 minutes at 40 kt or more | 346 | 14 |
| Emergency code | squawk 7500 / 7600 / 7700 held for at least a minute over 3+ reports; 7500 is shown as "code seen, not confirmed" | 28 | 28 |

**Normal patterns are labelled, not hidden:** near an airport or heliport (centre, or loops passing
within 1.5 km of one), helicopter, flight-school type, military trainer, glider or balloon, likely ATC
holding (airliner types or above 10,000 ft), survey grid, jittery positions, and known police,
medical, coastguard / search and rescue, firefighting, government and military aircraft
(plane-alert-db). The map shows the unexplained flags in colour and the rest in grey on request.

**Measured precision.** Nobody publishes false-positive rates for these rules, so random unexplained
flags were judged by eye from their tracks (`results/flights/precision_review.json`, review page
`web/flights_review.html`). Pass 1 found the problems; the fixes were made; pass 2 used a fresh sample:

| Check | Pass 1 | Pass 2 (after fixes) |
|---|---|---|
| Circling | 6 / 20 | 5 / 20 (25 %) |
| Loitering | 8 / 15 | 10 / 15 (67 %) |
| Emergency code | 0 / 8 (the readsb emergency field alone stayed on for hours) | 8 / 8 codes really set (squawk only); whether each was a real emergency cannot be seen in a track |
| Fast for its altitude | 0 / 7 | 0 / 7, so the check is off by default (`--fast-low`) |

Circling is still mostly ordinary flying that no label catches, so circling flags are a place to look,
not a finding. Small type fixes made after pass 2 (helicopter, military trainer and airliner types)
removed 6 sampled flags, all judged normal; they are not counted in the table above. Known blind spots:
serpentine paths cancel out, ground speed carries wind, barometric altitude is above sea level, not
ground.

**Privacy.** The layer flags behaviour, not people. No ICAO address, registration, callsign or owner
is written for any aircraft, so aircraft in the FAA's LADD and PIA privacy programs (readsb dbFlags 8
and 4) are covered too; PIA codes are never linked back to a registration. It shows a past day, not
live traffic. To ask for a flag to be removed, open an issue.

**Data and licenses.** adsb.lol globe history is ODbL 1.0, so the derived `web/flights/*.geojson` is
shared under ODbL with credit to adsb.lol; plane-alert-db is ODbL; OurAirports is public domain. Raw
tracks are not in this repository. Other ADS-B sources (OpenSky, ADS-B Exchange, airplanes.live,
adsb.fi) forbid republishing, so fetch them yourself under their terms and do not commit outputs.

```bash
zsh scripts/download.sh all              # includes the ADS-B day (~4 GB of ~53 GB extra)
python -m aerial.adsb_unusual            # writes web/flights/ and a 50-flag review sample
```

## Final rescue-footage scoring (one frozen run)

Settings (320 px tiles, no flip test-time augmentation, deployed model) were picked on the MONET
stand-in set and committed in [DECISIONS.md](DECISIONS.md) before this run. Earlier 12-13 scores of `hituav_only` and
`thermal_v1` on these sets had already been seen (note at the top). Person AP50 [95 % interval
from resampling groups of related frames]; recall at 0.1 false boxes per frame (threshold set on each test set).

| Model | AIResQ (1,988 frames, 2,643 people) | WiSARD (4,833 frames, 5,533 people) | MONET stand-in (used to choose) |
|---|---|---|---|
| **`hituav_only` (deployed)** | **0.449 [0.350, 0.630]**, recall 0.25 | 0.362 [0.253, 0.487], recall 0.20 | **0.429** |
| `thermal_v1` (HIT-UAV + BIRDSAI) | 0.342 [0.189, 0.459], recall 0.18 | 0.387 [0.289, 0.477], recall 0.27 | 0.319 |
| `thermal_v2` (frozen fix list: more thermal data, tiles, augmentation) | 0.419 [0.270, 0.686], recall 0.25 | 0.454 [0.352, 0.531], recall 0.30 | 0.333 |

What this says, plainly:
- **The fix list was a negative result on the set used to choose.** thermal_v2 barely moved past
  thermal_v1 on MONET and stayed well below the HIT-UAV-only model, so `hituav_only` was kept.
- **On the outside test footage the picture is mixed.** `hituav_only` is best on AIResQ; thermal_v2 is
  best on WiSARD (0.454 tiled, 0.487 full frame). The intervals overlap heavily, so no model is
  clearly better there, and the choice is not changed after looking.
- All three are level on the HIT-UAV official split (about 0.95).

Every other number (date folds, official split, BIRDSAI false alarms and persistence, detection per
look by altitude and size, false alarms per km²) is in [results/HEADLINE.md](results/HEADLINE.md) and
the JSON files under `results/`. Demo clip (BIRDSAI 371, 400 frames, 8 people): 2 alarm areas, 8 of 8
people found within 5 s.

## Models

| Model | Data | License of the weights |
|---|---|---|
| `hituav_only` (deployed, [download](https://huggingface.co/ovbrav/aerial-awareness)) | HIT-UAV | Any use (Apache-2.0; keep the NOTICE that credits HIT-UAV) |
| `thermal_v1` | HIT-UAV + every 10th BIRDSAI frame, thermal only, 896 px; fine-tuned from `core_v1` | Non-commercial only (starts from VisDrone-trained weights) |
| `thermal_v2` | thermal_v1 data + RGBTDronePerson thermal + BIRDSAI simulated, tiles, augmentation; fine-tuned from `thermal_v1` | Non-commercial only (same reason) |
| `hituav_fold{A,B,C}` | HIT-UAV minus the held-out days | Any use; exist for the honest score |
| `core_v1` | + VisDrone (traffic, colour) | Non-commercial only |

All sources, licenses and split rules: [DATASETS.md](DATASETS.md).

## Reproduce

Download the deployed model from [Hugging Face](https://huggingface.co/ovbrav/aerial-awareness) (Apache-2.0) and use its
path as `MODEL.pth` below, adding `--resolution 896` to `evaluate` and `persistence`, or train your own. The alarm step runs from the
committed demo mission without a model.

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
CaBuAr), multi-drone search planning that uses this detector's
measured recall at each altitude, and an "ask the sky" question layer on a local model. People are
counted as dots, never identified, and nothing here targets or follows specific individuals.
