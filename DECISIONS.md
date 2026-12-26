# Decisions log

Dated record of choices that could bias a result. Rule for this file: a setting is written here
**before** the test set it affects is scored with it. AIResQ and WiSARD are test sets only: no
image from either is ever used for training, adaptation, threshold picking or choosing settings.

## 2026-12-13: why the detector drops on real search footage (diagnosis, no tuning)

Source: `python -m aerial.diagnose` on the saved thermal_v1 detections (full-frame and the 2x
tiles, which existed before AIResQ or WiSARD were added: the tile size was fixed on HIT-UAV and
BIRDSAI). One threshold throughout, 0.744, the 0.1-false-boxes-per-frame point on the HIT-UAV
official split. Results are in `results/thermal_v1/*.diagnosis.json`. I also looked at 48 missed
people per test set.

| | HIT-UAV official | AIResQ | WiSARD |
|---|---|---|---|
| Person height, median (quartiles) | 19 px (16-23) | 11 px (8-18) | 27 px (19-45) |
| People under 16 px | 24 % | 69 % | 18 % |
| AP at IoU 0.5 / IoU 0.25 | 0.947 / 0.975 | 0.245 / 0.424 | 0.389 / 0.491 |
| Recall at 0.744 (full frame / tiles) | 0.78 | 0.09 / 0.24 | 0.19 / 0.26 |
| False boxes per frame at 0.744 | 0.10 | 0.02 | 0.03 |
| Image mean grey level (training set: 129) | 127 | 88 | 87 |
| Person minus surroundings, median | +85 | +93 | +92 |

Correction, 2026-12-24: pixel sizes are measured in the image files as published. In AIResQ, 1,067 of the 1,988
files are 1280x1024 and look like 2x enlargements of a 640x512 sensor image, so people there are about
half as tall on the sensor as these numbers say. The 11 px median and the 69 % mix two scales. Halving
those files gives a median of 8.8 px and 92 % under 16 px (`results/airesq_person_heights.json`). The 2x enlargement
is inferred from the images, not confirmed by the dataset's authors. The large files are exactly the 2024-06-12
frames, so this set cannot separate the effect of image size from that of the day.

What it says:

1. **AIResQ is mainly a size problem.** Two thirds of its people are under 16 px, a size the
   model saw in only a quarter of HIT-UAV. Full-frame recall below 16 px is 1-5 %; 2x tiles lift
   the 8-16 px bin from 5 % to 26 %. The missed people in the review sheet are clear warm blobs
   on paths and forest edges, not hidden ones.
2. **Boxes are loose on small people.** AP nearly doubles on AIResQ when IoU 0.25 is accepted
   (0.245 to 0.424). Part of the "gap" is a 1-2 px box offset on 10 px people, which a searcher
   would still count as found. Both IoU levels are reported from now on.
3. **WiSARD is not a size problem.** Its people are larger than HIT-UAV's, yet recall on people
   over 32 px is 28 % against 88 % on HIT-UAV. The missed people are oblique, close-range views
   of standing or crouching people in dark forest scenes, a viewpoint HIT-UAV (mostly 60-130 m,
   steep angles, campus) barely covers. Several WiSARD flights score 0 % while others reach 75 %.
4. **The model is under-confident off-domain, not over-firing.** At the HIT-UAV threshold it
   makes 3-5 times fewer false boxes on the new footage, and many missed people get some score
   below the threshold. A threshold set on HIT-UAV is too strict elsewhere; a deployed threshold
   has to come from footage like the target's, which is why a stand-in set is needed.
5. **Brightness differs, polarity does not.** Both test sets are darker overall (mean 87-88 vs
   127-129) with the same person contrast, and every person is warmer than its surroundings, so
   no hot-black inversion is needed. Brightness and contrast augmentation is a reasonable bet.

## 2026-12-13: frozen fix list for the next model (before any rerun on AIResQ or WiSARD)

From the diagnosis above and the domain-gap research report (Dec 13):

- **Training data, chosen by rule, not by score.** Rule: every public aerial thermal person
  dataset whose license allows a public repo and published weights, with no overlap with AIResQ
  or WiSARD. Today that adds RGBTDronePerson (thermal half, CC BY 4.0; rider mapped to person,
  crowd boxes dropped) and about 5,000 BIRDSAI simulated frames with people (CDLA-Permissive,
  at most a quarter of each batch). Excluded: AIResQ's own training set (same group as the
  benchmark), WIT-UAS (no license), NII-CU (no-derivatives), VTUAV-det (no license).
- **Tiled training**: 320 px tiles with 25 % overlap plus full frames, about 10 % empty tiles.
- **Photometric augmentation**: brightness, gamma, contrast, blur, downscale, noise. No
  inversion.
- **Settings and thresholds are picked on MONET** (CC BY 4.0, a stand-in set kept out of
  training): tile size 320 vs 256, flip test-time augmentation on or off, and the threshold for
  0.1 and 0.5 false boxes per frame.
- **One scoring run** of old and new model on AIResQ and WiSARD after the choices above are
  written here, with flight-level intervals, AP50 and AP25, recall at fixed false alarms, and
  recall by size. No reruns after looking. If the new model is worse, that is reported too.
- Every results table keeps the HIT-UAV + BIRDSAI-only row so the effect of the added data shows.

## 2026-12-14: choices made on MONET, written before the one AIResQ / WiSARD scoring run

thermal_v2 (the frozen fix list above) finished 12 epochs. Person AP50 on the MONET stand-in
(1,886 frames, 3,729 people), all three models, no AIResQ or WiSARD numbers looked at for v2:

| Model | Full frame | Tiles 352 | Tiles 320 | Tiles 256 | Recall at 0.1 false boxes/frame (tiles 320) |
|---|---|---|---|---|---|
| thermal_v1 (HIT-UAV + BIRDSAI) | 0.267 | 0.307 | 0.319 | 0.308 | 0.271 |
| hituav_only | 0.351 | 0.426 | **0.429** | 0.413 | **0.348** |
| thermal_v2 (fix list) | 0.275 | 0.333 | 0.333 | 0.323 | 0.208 |

On the official HIT-UAV split all three are level (0.947 / 0.951 / 0.948 full frame).

Choices, fixed now:
- **Tile size 320** (best or tied-best for every model; 256 is worse and slower).
- **Flip test-time augmentation: off** (not run on MONET, so not used).
- **Thresholds from MONET, tiles 320** (score at which MONET gives that many false boxes per frame):

| Model | 0.5 false boxes/frame | 0.1 false boxes/frame |
|---|---|---|
| thermal_v1 | 0.0853 | 0.3572 |
| hituav_only | 0.2216 | 0.5732 |
| thermal_v2 | 0.3083 | 0.6399 |

- **Deployed model: hituav_only**, because it is best on MONET. The fix list did not close the gap
  on the stand-in: the added data and augmentation moved thermal_v2 only slightly above thermal_v1
  and well below the HIT-UAV-only model. Reported as a negative result.
- Next and last: score all three once on AIResQ and WiSARD, full frame and tiles 320, recall at the
  thresholds above, AP50 and AP25, flight-level intervals. No reruns after looking.

## 2026-12-21: search-operations metrics (written before they are computed)

Run on saved and new detections, no training and no threshold picking:

- **Model and settings, frozen**: the deployed hituav_only settings, tiles 320, thresholds 0.5732
  (0.1 false boxes per frame on MONET) and 0.2216 (0.5 per frame), both found on MONET for
  hituav_only.
- **Date folds A/B/C**: scored with the three fold models (same recipe, each trained without its
  test days), because hituav_only was trained on every HIT-UAV day. The thresholds come from
  hituav_only and are not re-tuned per fold. AIResQ and WiSARD are scored with hituav_only.
- **Metrics**: false alarms per km² of imaged ground, false alarms per frame, false alarms per true
  find (the main number), and review seconds per true find = false alarms per find x a fixed review
  time per alarm. **Assumption: 10 s of review per alarm** (also reported at 5 s and 20 s). A false
  alarm is a person box at or above the threshold with IoU < 0.5 to every unmatched person label.
- **Ground footprint**: from per-image altitude and camera angle with the camera's thermal field of
  view, ground beyond 1 km slant range not counted. HIT-UAV: file name, DJI Zenmuse XT2 25 x 20
  degrees. AIResQ: DJI RelativeAltitude and GimbalPitch from each image, field of view per camera
  model from DJI's published thermal specs. WiSARD has no altitude, so per-frame rates only.
- **Intervals**: bootstrap 95% by whole flight or sequence (aerial.bootstrap clusters; AIResQ frames
  without a time in the name are grouped by camera and capture hour from the image metadata).

## 2026-12-22: search simulation with correlated repeat looks (written before it runs)

The simulator treats every one-second look as an independent chance of detection, which is optimistic:
saved AIResQ and WiSARD detections show repeat looks at the same person are strongly correlated
(results/search/repeat_look_correlation.json: latent rho about 0.6-0.75 at 5-10 s, 0.25-0.45 at
30 s or 300 frames).

- **Model** (aerial/search/sim.py, CorrelatedLooks, off by default): Gaussian copula. A look detects the
  person when z = sqrt(rho) u + sqrt(1 - rho) e < Phi^-1(p_eff), p_eff = rate x canopy visibility. Each
  look keeps probability p_eff; only the dependence changes. e comes from the same uniform draw the
  independent model uses and u from a separate stream, so worlds and paths stay the same, and rho = 0
  must reproduce results/search/benchmark_measured_recall.json exactly (the run stops otherwise).
- **Modes**: "person", one u per person for the whole search, shared by all drones (the pessimistic end);
  "pass", u redrawn when the person has not been looked at for 60 s or a different drone looks.
- **Grid, all rows reported**: rates 0.80 (reference), 0.4408 (AIResQ) and 0.4106 (WiSARD), the measured
  recalls at 0.1 false boxes/frame on MONET; rho 0, 0.25, 0.5, 0.75, 0.9, 1.0; "person" with lawnmower,
  spiral and greedy, "pass" with spiral only; 50 seeds, 120 min, 3 drones, everything else as
  benchmark.py.
- **Reported**: share of people found by 15/30/60/90/120 min with 95% bootstrap intervals over seeds
  (10,000 draws), and mean POS at 120 min. Output results/search/benchmark_correlated_looks.json.
- **Unchanged**: decoys and noise, and the planners' own map update, which still assumes independent looks.
- **Check done before the run** (2026-12-22): rho 0 in both modes gave identical POS curves and find times
  to the independent model for all three planners (seeds 0 and 7, rates 0.8 and 0.4408), with one math
  thread. With several threads the greedy planner's k-means differs slightly from run to run even
  without this change, so every simulation runs with one thread per worker.

## 2026-12-22: correlated looks, 500 seeds where it matters (k1, written before it runs)

The 50-seed cells of results/search/benchmark_correlated_looks.json are uncertain by about 14 points,
too wide for the paper. Same model and code (aerial/search/correlated_looks.py `one`, mode "person");
only the grid and the seed count change.

- **Grid, all rows reported**: rates 0.4408 (AIResQ) and 0.4106 (WiSARD), the measured recalls at 0.1
  false boxes/frame on MONET; rho 0, 0.42, 0.5, 0.6, 0.72, 0.75; lawnmower, spiral and greedy; seeds 0-499.
  Plus the ends of each rate's 95% interval from results/sar_ops_metrics.json (AIResQ 0.2446 and 0.7125,
  WiSARD 0.3178 and 0.5207; the request rounded them to 0.25/0.70 and 0.31/0.52) at rho 0.6 with spiral
  only, seeds 0-499. 120 min, 3 drones, everything else as benchmark.py.
- **Check**: seeds 0-49 run first in each block and must reproduce the 50-seed run's saved rows exactly
  where the grids overlap (rates 0.4408/0.4106, rho 0/0.5/0.75, all planners); the run stops otherwise.
- **Reported**: share found by 15/30/60/90/120 min with 95% bootstrap intervals over seeds (10,000
  draws), mean POS at 120 min; paired differences between planners by seed (spiral - lawnmower, greedy -
  lawnmower, greedy - spiral) for found by 120 min and mean POS at 120, 95% paired bootstrap intervals.
- **Output**: results/search/benchmark_correlated_looks_500.json, committed after each block (AIResQ rate,
  WiSARD rate, interval ends). Resumable from ~/local/cpu_work/correlated_looks_500/rows.jsonl.

## 2026-12-26: correlated looks, 500 seeds, rho 0.25 and 0.9 (after-the-fact sensitivity, written before it runs)

This is an after-the-fact description of results that already exist. It changes no headline, model choice or setting.
- **What**: the k1 run unchanged (mode "person", rates 0.4408 and 0.4106 as locked above, all three planners, seeds
  0-499, 120 min, 3 drones) at two more correlation strengths, rho 0.25 and 0.9. They bracket the measured latent
  correlation (about 0.25-0.45 at 30 s, 0.6-0.75 at 5-10 s) from outside the k1 grid.
- **Check**: both values are in the 50-seed grid, so seeds 0-49 run first and must reproduce the saved 50-seed rows
  exactly wherever the grids overlap; the run stops otherwise.
- **Script and output**: aerial/search/correlated_looks_500_rho.py ->
  results/search/benchmark_correlated_looks_500_rho.json, committed after each rate block.

## 2026-12-25: AIResQ recall by person height at sensor scale (after-the-fact description, written before it runs)

This is an after-the-fact description of results that already exist. It changes no headline, model choice or setting.
- **What**: recall of the frozen hituav_only detector on AIResQ (320 px tiles, saved detections, threshold 0.5732,
  IoU >= 0.5, as aerial/sar_extra.py) split by label box height, in bins 0-6, 6-8, 8-10, 10-12, 12-16, 16-24, 24+ px.
- **Sensor scale**: heights on the 1,067 frames stored at 1280x1024 are halved, on the assumption that those files
  are 2x enlargements of the 640x512 sensor (results/image_sizes_upscale_check.json). File-pixel bins and
  per-image-size bins are reported beside it.
- **Intervals**: 95% bootstrap (2,000 draws, seed 0) over the 10 AIResQ resampling groups from the regrouping
  (aerial.bootstrap.group_of, 10945d9). These are groups of related frames, not flights.
- **Script and output**: scripts/airesq_recall_by_height.py -> results/airesq_recall_by_height.json. The overall
  rate must equal results/sar_misses.json (0.4408, 2,643 people) or the script stops.

## 2026-12-25: WiSARD recall per site (after-the-fact description, written before it runs)

This is an after-the-fact description of results that already exist. It changes no headline, model choice or setting.
- **What**: recall per site, not "leave one site out": no model is retrained. The saved detections of the frozen
  hituav_only model on WiSARD (320 px tiles, threshold 0.5732, IoU >= 0.5) are split by the site in the folder
  name. For each site: frames, people, sequences, recall and a 95% bootstrap over that site's sequences (2,000
  draws, seed 0). The number of sites and the spread across them are reported; sites with under 30 people or
  under 5 sequences are flagged.
- **Only WiSARD records a site.** AIResQ, HIT-UAV and MONET get no per-site rows.
- **Caveat**: some WiSARD people are not labelled (a spot check found clearly visible people in frames with empty
  label files in four folders). Recall counts labelled people only, so sites holding those folders may read
  differently for that reason alone.
- **Script and output**: scripts/recall_per_site.py -> results/recall_per_site.json. The all-sites rate must equal
  results/sar_misses.json (0.4106, 5,533 people) or the script stops.
