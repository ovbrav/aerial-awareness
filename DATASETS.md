# Datasets

Every dataset this project trains or tests on, where it comes from, and what its license allows.
Raw data lives outside this repo (`~/datasets/aerial-awareness/raw/`) and is never committed.
`scripts/download.sh all` fetches everything below that is marked "downloaded", records a SHA-256 for
each file, and can be re-run safely.

## License tiers

- **Tier A, permissive.** Training on it is fine for weights released under any license. Credit required.
- **Tier B, non-commercial or research-only.** Fine for this non-commercial portfolio project and for
  benchmarks. Any model weights trained on Tier B data are published with a non-commercial note.
- **Not used yet.** License unclear, missing, or behind a sign-up. Listed so the gap is visible.

## Model weights and their licenses

| Weights | Trained on | Can be used for |
|---|---|---|
| `hituav_only` (deployed), `hituav_fold{A,B,C}` | HIT-UAV only, from the public RF-DETR checkpoint | Any use, with dataset credit |
| `core_v1` | HIT-UAV + BIRDSAI + VisDrone | **Non-commercial only**, because VisDrone is research / non-commercial |
| `thermal_v1`, `thermal_v2` | thermal data only, but fine-tuned from `core_v1` (v2 from v1) | **Non-commercial only**, inherited from `core_v1` |
| Damage model (planned) | xBD | **Non-commercial only** (CC BY-NC-SA 4.0) |
| Burn-scar model (planned) | CaBuAr | Any use, with credit |

Code is MIT/Apache-style; RF-DETR base weights are Apache-2.0 (sizes Large and below only).

## Downloaded (phase 1, Dec 2026)

| Dataset | Module | What it is | License | Tier | Size |
|---|---|---|---|---|---|
| [HIT-UAV](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset) | Search & rescue, traffic | 2,898 drone thermal images: people, cars, bicycles, other vehicles, 60-130 m altitude, day and night (first number of the file name: 0 = day, 1 = night, per the [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10119175)) | CC BY 4.0 (repo LICENSE); CC0 1.0 on its Zenodo record (v1.2.1). Both allow this use; credit given | A | ~1.2 GB |
| [BIRDSAI / Conservation Drones](https://lila.science/datasets/conservationdrones) | Search & rescue, wildlife | ~62k night thermal frames from fixed-wing drones in Southern Africa: humans and animals, with track IDs | CDLA-Permissive 1.0 (LILA page) | A | 4 GB real |
| BIRDSAI simulated | Synthetic rare cases | AirSim-rendered thermal videos of humans and animals | CDLA-Permissive 1.0 | A | 42 GB |
| [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) | Traffic, crowd, parking | 10k drone images, 10 classes (pedestrian, car, van, truck, bus, motor...) | Research / non-commercial (no LICENSE in repo; mirrors list CC BY-NC-SA 3.0 or CC BY-SA 3.0) | B | 1.9 GB |
| [CaBuAr](https://huggingface.co/datasets/DarthReca/california_burned_areas) | Disaster: wildfire | Sentinel-2 pre/post-fire image pairs with CAL FIRE burn masks, 512x512 patches + ChaBuD test split | CDLA-Permissive 2.0 (HF card); credit Sentinel-2 / Copernicus and CAL FIRE | A | 6.5 GB |
| [adsb.lol globe history](https://github.com/adsblol/globe_history_2026) | Flight data source | One full day (2026-12-11) of worldwide aircraft tracks, one JSON file per aircraft | ODbL 1.0 | A | 3.8 GB |
| [AIResQ Benchmark](https://zenodo.org/records/17405074) | Stress test only, never trained on: footage from rescue organizations | 1,988 thermal frames (1,067 at 1280x1024, which look like 2x enlargements of 640x512, and 921 at 640x512); the paper describes them both as real operational data with rescue organizations and police plus joint exercises, and as simulated search missions, 2,643 people, one class | CC BY 4.0 (Büttner et al.) | A | 1.6 GB |
| [WiSARD](https://sites.google.com/uw.edu/wisard/) thermal | Stress test only, never trained on: forest, snow, dusk, night | 29,878 thermal frames from 39 flights in Washington, 20-120 m; every 5th labelled frame used (4,833 frames, 5,533 people) | MIT-style notice on the project page, (c) 2022 Broyles, Hayner, Leung; cite IROS 2022. Read 2026-12-13; the lab was also emailed on 2026-12-12 | A | 2.3 GB (thermal only kept) |
| [RGBTDronePerson](https://nnnnerd.github.io/RGBTDronePerson) thermal | Training (thermal_v2) | 6,125 drone thermal frames (640x512), mostly tiny people (median 14 px); rider mapped to person, crowd and uncertain regions greyed out | CC BY 4.0 (Zhang et al., ISPRS J. 2023; project page read 2026-12-13) | A | 0.5 GB thermal kept |
| [MONET](https://github.com/fabiopoiesi/monet_dataset) validation | Stand-in set for choosing settings only | 1,886 rural thermal frames (800x600), two sequences, 3,729 people; never trained on, never a headline | CC BY 4.0 (Riz et al., CVPRW 2023; FBK page) | A | 0.9 GB |
| [plane-alert-db](https://github.com/sdr-enthusiasts/plane-alert-db) | Flight layer labels | About 17,600 aircraft in categories such as police, medical, coastguard, survey, military; used only to label flags as likely normal | ODbL 1.0 | A | 2 MB |
| [OurAirports](https://ourairports.com/data/) | Flight data context | airports.csv, used to set aside circuits near airports and heliports | Public domain | A | 13 MB |
| [xBD / xView2](https://xview2.org) | Disaster: building damage | Maxar satellite pre/post-disaster pairs (1024x1024, ~0.5 m), building polygons with 4 damage levels; train + tier3 + test + holdout | CC BY-NC-SA 4.0; imagery from the Maxar Open Data Program. Downloaded by Oliver after sign-up (Evaluation Only track) | B | 32.5 GB PNG set + 55 GB GeoTIFF set |

Mirrors: VisDrone comes from the Ultralytics release mirror of the official zips. BIRDSAI comes
from LILA's Google Cloud bucket.

## Not used yet

| Dataset | Would help with | Why it is waiting |
|---|---|---|
| [SeaDronesSee](https://seadronessee.cs.uni-tuebingen.de) | People and boats in open water | Data license not confirmed (the paper is CC BY 4.0, which does not cover the data). |
| [AU-AIR](https://bozcani.github.io/auairdataset) | Low-altitude traffic | Project site says CC BY; download link and annotation license field still to check. Would be the Tier A traffic set. |
| [WAID](https://github.com/xiaohuicui/WAID) | Wildlife (RGB, 6 species) | Repo has no license, so no rights granted. |
| [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) | Floods | No license on the repo. |
| Sentinel-2 / Landsat scenes | Live satellite layer | Free and open (Copernicus terms, USGS public domain). Pulled per area of interest at build time, not in bulk. |

## Held-out test sets

Kept separate from training from day one, checked for duplicate and near-duplicate images
(perceptual hash) against every training image before any number is reported:

- **Thermal:** BIRDSAI official test split + HIT-UAV test split.
- **Rescue-organization and staged search footage, never trained on:** AIResQ Benchmark and WiSARD thermal (`aerial/build_zeroshot.py`).
- **Traffic:** VisDrone test-dev.
- **False alarms:** drone-free and person-free scenes (empty frames from the sets above, plus the
  COCO negatives already used in drone-detector).
- **Burn scars:** CaBuAr / ChaBuD test split.

## Derived outputs

- `web/flights/*.geojson`, `*.summary.json` and `review_sample.json` are derived from adsb.lol data (ODbL 1.0) and plane-alert-db (ODbL 1.0), so they are shared under ODbL 1.0 with attribution to adsb.lol contributors and the SDR-Enthusiasts plane-alert-db contributors. They hold places, times, aircraft categories and type designators only, no aircraft identifiers.
- `web/missions/*/frames` are frames from BIRDSAI TestReal (CDLA-Permissive 1.0, Bondi et al., WACV 2020).
- `coco/thermal_v1` (HIT-UAV + every 10th BIRDSAI training frame) and `coco/hituav_dates/fold{A,B,C}` (HIT-UAV held out by capture day) are built by `aerial/build_thermal.py`; both are tier A.

## Libraries with their own licenses

- Lost-person ring radii and terrain shares come from SAREnv (Grøntved et al., Drones 2025; code MIT), which fits Robert Koester's ISRID data. SAREnv is cloned to raw/sarenv for reference, not vendored.

- Tracking uses Roboflow `trackers` (Apache-2.0), not the Ultralytics tracker (AGPL-3.0).
