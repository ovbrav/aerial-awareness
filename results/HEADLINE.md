| Test | Metric | This project | Note | Published baseline |
|---|---|---|---|---|
| **HIT-UAV held out by capture day** (headline; 3 folds pooled) | person AP50 [95% CI] | pending | per fold: pending | none published |
| HIT-UAV official split, *optimistic* (thermal_v1) | person AP50 [95% CI] | 0.947 [0.918, 0.965] | same flights in train and test | YOLOv8-s 0.937 (arXiv 2611.11735, Table XIII, 3 seeds); HIT-UAV paper's YOLOv4 0.899 (arXiv 2204.03245, Table 4) |
| HIT-UAV official split, *optimistic* (thermal_v1) | 4-class mAP50 | 0.886 |  | YOLOv4 0.848 (HIT-UAV paper, arXiv 2204.03245, Table 4) |
| Detection per look, official split (thermal_v1) | threshold 0.7441 | 0.778 [0.762, 0.794] | 2611 people | n/a |
| False alarms per km² imaged (thermal_v1) | threshold 0.7441 | 22.4 | 2.543 km² in 579 frames | no standard exists |
| **Zero-shot AIResQ, real SAR missions** (thermal_v1) | person AP50 [95% CI] | 0.245 [0.079, 0.391] | recall 0.19 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **Zero-shot AIResQ, real SAR missions** (thermal_v1, 2x tiles) | person AP50 [95% CI] | 0.354 [0.185, 0.486] | recall 0.19 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **Zero-shot WiSARD, Washington forest/snow/night** (thermal_v1) | person AP50 [95% CI] | 0.389 [0.302, 0.481] | recall 0.30 at 0.1 false boxes/frame; never trained on | none comparable |
| **Zero-shot WiSARD, Washington forest/snow/night** (thermal_v1, 2x tiles) | person AP50 [95% CI] | 0.364 [0.265, 0.459] | recall 0.24 at 0.1 false boxes/frame; never trained on | none comparable |
| **Zero-shot AIResQ, real SAR missions** (core_v1) | person AP50 [95% CI] | 0.214 [0.065, 0.349] | recall 0.16 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **Zero-shot AIResQ, real SAR missions** (core_v1, 2x tiles) | person AP50 [95% CI] | 0.338 [0.179, 0.498] | recall 0.19 at 0.1 false boxes/frame; never trained on | AIResQ authors ~0.55 when trained on it |
| **Zero-shot WiSARD, Washington forest/snow/night** (core_v1) | person AP50 [95% CI] | 0.404 [0.299, 0.487] | recall 0.32 at 0.1 false boxes/frame; never trained on | none comparable |
| **Zero-shot WiSARD, Washington forest/snow/night** (core_v1, 2x tiles) | person AP50 [95% CI] | 0.444 [0.344, 0.526] | recall 0.34 at 0.1 false boxes/frame; never trained on | none comparable |
