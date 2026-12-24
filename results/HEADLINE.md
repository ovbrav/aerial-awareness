| Test | Metric | This project | Note | Published baseline |
|---|---|---|---|---|
| **HIT-UAV held out by capture day** (headline; 3 folds pooled) | person AP50 [95% CI] | 0.842 [0.785, 0.880] | per fold: A 0.937, B 0.769, C 0.575 | held-out HIT-UAV tests also in arXiv 2611.20127, SkySplit-UAV (Ouyang et al. 2026) and thermal-uav-detection (different folds) |
| HIT-UAV official split, *optimistic* (thermal_v1) | person AP50 [95% CI] | 0.947 [0.918, 0.965] | same flights in train and test | YOLOv8-s 0.937 (arXiv 2611.11735, Table XIII, 3 seeds); HIT-UAV paper's YOLOv4 0.899 (arXiv 2204.03245, Table 4) |
| HIT-UAV official split, *optimistic* (thermal_v1) | 4-class mAP50 | 0.886 |  | YOLOv4 0.848 (HIT-UAV paper, arXiv 2204.03245, Table 4) |
| Detection per look, official split (thermal_v1) | threshold 0.7441 | 0.778 [0.762, 0.794] | 2611 people | n/a |
| False alarms per km² imaged (thermal_v1) | threshold 0.7441 | 22.4 | 2.543 km² in 579 frames | no matched comparison |
| HIT-UAV official split, *optimistic* (hituav_only) | person AP50 [95% CI] | 0.951 [0.920, 0.965] | same flights in train and test | YOLOv8-s 0.937 (arXiv 2611.11735, Table XIII, 3 seeds); HIT-UAV paper's YOLOv4 0.899 (arXiv 2204.03245, Table 4) |
| HIT-UAV official split, *optimistic* (hituav_only) | 4-class mAP50 | 0.868 |  | YOLOv4 0.848 (HIT-UAV paper, arXiv 2204.03245, Table 4) |
| Detection per look, official split (hituav_only) | threshold 0.6994 | 0.777 [0.761, 0.793] | 2611 people | n/a |
| False alarms per km² imaged (hituav_only) | threshold 0.6994 | 22.0 | 2.543 km² in 579 frames | no matched comparison |
| **AIResQ, rescue-organization footage** (hituav_only, whole frame) | person AP50 [95% CI] | 0.310 [0.157, 0.520] | recall 0.20 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **AIResQ, rescue-organization footage** (hituav_only, 352 px tiles) | person AP50 [95% CI] | 0.447 [0.342, 0.649] | recall 0.23 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **AIResQ, rescue-organization footage** (hituav_only, 320 px tiles, final frozen run) | person AP50 [95% CI] | 0.449 [0.350, 0.630] | recall 0.25 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **WiSARD, Washington forest/snow/night** (hituav_only, whole frame) | person AP50 [95% CI] | 0.427 [0.324, 0.540] | recall 0.25 at 0.1 false boxes/frame; never trained on | none comparable |
| **WiSARD, Washington forest/snow/night** (hituav_only, 352 px tiles) | person AP50 [95% CI] | 0.359 [0.246, 0.488] | recall 0.19 at 0.1 false boxes/frame; never trained on | none comparable |
| **WiSARD, Washington forest/snow/night** (hituav_only, 320 px tiles, final frozen run) | person AP50 [95% CI] | 0.362 [0.253, 0.487] | recall 0.20 at 0.1 false boxes/frame; never trained on | none comparable |
| **AIResQ, rescue-organization footage** (thermal_v1, whole frame) | person AP50 [95% CI] | 0.245 [0.093, 0.390] | recall 0.19 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **AIResQ, rescue-organization footage** (thermal_v1, 352 px tiles) | person AP50 [95% CI] | 0.354 [0.185, 0.486] | recall 0.19 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **AIResQ, rescue-organization footage** (thermal_v1, 320 px tiles, final frozen run) | person AP50 [95% CI] | 0.342 [0.189, 0.459] | recall 0.18 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **WiSARD, Washington forest/snow/night** (thermal_v1, whole frame) | person AP50 [95% CI] | 0.389 [0.302, 0.481] | recall 0.30 at 0.1 false boxes/frame; never trained on | none comparable |
| **WiSARD, Washington forest/snow/night** (thermal_v1, 352 px tiles) | person AP50 [95% CI] | 0.364 [0.265, 0.459] | recall 0.24 at 0.1 false boxes/frame; never trained on | none comparable |
| **WiSARD, Washington forest/snow/night** (thermal_v1, 320 px tiles, final frozen run) | person AP50 [95% CI] | 0.387 [0.289, 0.477] | recall 0.27 at 0.1 false boxes/frame; never trained on | none comparable |
| **AIResQ, rescue-organization footage** (thermal_v2, whole frame) | person AP50 [95% CI] | 0.351 [0.186, 0.575] | recall 0.22 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **AIResQ, rescue-organization footage** (thermal_v2, 320 px tiles, final frozen run) | person AP50 [95% CI] | 0.419 [0.270, 0.686] | recall 0.25 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **WiSARD, Washington forest/snow/night** (thermal_v2, whole frame) | person AP50 [95% CI] | 0.487 [0.377, 0.574] | recall 0.35 at 0.1 false boxes/frame; never trained on | none comparable |
| **WiSARD, Washington forest/snow/night** (thermal_v2, 320 px tiles, final frozen run) | person AP50 [95% CI] | 0.454 [0.352, 0.531] | recall 0.30 at 0.1 false boxes/frame; never trained on | none comparable |
| **AIResQ, rescue-organization footage** (core_v1, whole frame) | person AP50 [95% CI] | 0.214 [0.065, 0.349] | recall 0.16 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **AIResQ, rescue-organization footage** (core_v1, 352 px tiles) | person AP50 [95% CI] | 0.338 [0.179, 0.498] | recall 0.19 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **WiSARD, Washington forest/snow/night** (core_v1, whole frame) | person AP50 [95% CI] | 0.404 [0.299, 0.487] | recall 0.32 at 0.1 false boxes/frame; never trained on | none comparable |
| **WiSARD, Washington forest/snow/night** (core_v1, 352 px tiles) | person AP50 [95% CI] | 0.444 [0.344, 0.526] | recall 0.34 at 0.1 false boxes/frame; never trained on | none comparable |
| Fold A: detection per look / false alarms per km² | threshold 0.7689 | 0.570 / 44.1 | 6641 people, 1.679 km² | n/a |
| Fold B: detection per look / false alarms per km² | threshold 0.8386 | 0.293 / 18.6 | 5103 people, 5.588 km² | n/a |
| Fold C: detection per look / false alarms per km² | threshold 0.6222 | 0.474 / 19.2 | 568 people, 5.732 km² | n/a |
