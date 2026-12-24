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

## 2026-12-24: rescue model experiment, WiSARD in training, POP as the blind test (written before any check or run)

Locked and pushed before any check or training run. Nothing in it changes because of a score. Approved by Oliver on 2026-12-24.

### Question and rule change

Does replacing half of each training epoch with WiSARD thermal footage improve person detection on POP, a dataset this project has never used?

The rule "WiSARD is a test set only" ends for models whose names start with `next_`. Their WiSARD scores are never reported. The released model, `hituav_only`, never trained on WiSARD, so its WiSARD scores stay valid. AIResQ is still never used for training or for choosing settings. It has one new use, in the go or no-go check below.

### Training data

Every epoch has 8,116 images.

| Run | HIT-UAV official training images | Added images | Seeds |
| --- | --- | --- | --- |
| `next_new` | 2,029, each used 2 times | 4,058 from WiSARD | 0, 1, 2 |
| `next_ctrl` | 2,029, each used 4 times | none | 0, 1, 2 |
| `next_ablA` | 2,029, each used 2 times | 4,058 from RGBTDronePerson | 0 |
| `next_ablB` | 2,029, each used 2 times | 4,058 from WiSARD sites Airfield, Baker and Carnation | 0 |

- WiSARD images are split equally between sites, then equally between the labelled flight folders of each site, evenly spaced in time. A folder that is too short gives all its frames, and the others in that site share the shortfall.
- An empty label file means the image has no person.
- POP, both AIResQ sets, MONET, BIRDSAI and simulated images are never trained on.

### Training settings

- RF-DETR Large from the public checkpoint `rf-detr-large-2026.pth` (SHA-256 starting 0f4e20e1), with rfdetr 1.13.1 and torch 2.15.0.
- 896 px, batch 2, gradient accumulation 8, learning rate 1e-4, cosine schedule, 1 warm-up epoch, 15 epochs, no early stopping.
- Multi-scale is off. Scale jitter and the default augmentation stay as they were for `hituav_only`. No vertical flips.
- The weights that count are the averaged weights after the last epoch (`last_ema.pth`), never the best epoch.

### Five checks before training

1. **Did extra data help its own starting model?** Compare `thermal_v2` with `thermal_v1` on saved detections (320 px tiles, person AP50) for each WiSARD recording session and each AIResQ date with at least 30 labelled people. Stop if `thermal_v2` is lower in more than half of these groups.
2. **Are people boxed the same way?** Measure how much of a person's box the warm spot fills, in width and in height, as a median per dataset. If WiSARD differs from HIT-UAV by more than 20 percentage points in either and RGBTDronePerson does not, the two swap roles.
3. **Shared images.** Compare all sets with the existing near-copy rule. Remove any added training image that matches a MONET or AIResQ image. HIT-UAV's official split is left as published, because all runs share it.
4. **Merging by size.** Use whole-image boxes of 16 px or more and tile boxes under 16 px. Adopt this for every model only if it beats plain 320 px tiles by at least 0.02 AP50 for `hituav_only` on MONET. AIResQ and WiSARD are reported but do not decide.
5. **Speed.** Run 500 steps, then delete the result. If one training image takes over 0.25 seconds, drop both ablations.

### Go or no-go before POP is opened

Go only if both hold, averaged over three seeds:

- `next_new` scores at least 0.93 person AP50 on the HIT-UAV official split.
- `next_new` is no more than 0.03 below `next_ctrl` on the average of AIResQ and MONET.

Otherwise POP stays unopened. The comparison runs repeat HIT-UAV far more often than `hituav_only` did, so their MONET scores are also reported beside `hituav_only` to show if that hurt them.

### Blind test on POP

- Oliver gives a second yes, after the AIAA abstract is submitted.
- Nobody, including Claude, views an image, label or prediction before the raw scores are pushed. Scripts may print only file names, label format, counts, image sizes and the number of near copies of training images. Near copies are removed from the test.
- Images are shrunk to 640x512. If labelled people are darker than the ring around them in more than half of the images, all images are inverted.
- Every new model and `hituav_only` are scored once, with one command. If the script crashes, only the crash is fixed, and that is noted.
- Recording days: 2023-11-10 (F1 to F3), 2023-11-28 (F4, F5), 2023-12-02 (F6), 2024-01-16 (F7 to F9), 2024-02-01 (F10 to F12), 2024-03-28 (F13, F14), 2024-04-11 (F15, F16), 2024-04-12 (T1), 2024-04-17 (T2), 2024-04-21 (T3). If the files can't be matched to these, stop and ask.

### Pass mark

The gain for a day is person AP50 of `next_new` minus `next_ctrl`, each averaged over three seeds. The experiment passes only if all four hold:

1. The average of the ten day gains is at least 0.05.
2. Its 95% range (average ± 2.26 × standard deviation ÷ √10) stays above zero.
3. Each `next_new` run beats the `next_ctrl` run with the same seed.
4. `next_new` also beats the released `hituav_only`, averaged over the ten days.

If the average gain is above zero but any rule fails, the result is "mixed" and no improvement is claimed. If it is zero or below, the result is "no improvement". The ablations help explain the result and never decide it.

Also reported per day: AP at 25% overlap, recall by size, and recall at 0.1 false alarms per image with the threshold taken from MONET. Hits are counted by 50% overlap and also by box centre inside the label grown by 1.5 px.

### Stops and protections

- The experiment ends after the one POP scoring, whatever it shows.
- Existing weights and results are fingerprinted before the start and checked again at the end.
- Stop and ask if a run uses more than 56 GB of memory, a run fails three times, or total Mac time passes 85 hours.
- No weights trained on WiSARD are released unless the experiment passes and the WiSARD question is settled. The lab has not replied to the December 12 email.

### Addition, 2026-12-24 (before any training): WiSARD empty labels and the near-copy test

Found while reviewing the built training sets. No model had been trained for this experiment, and no score of
any trained or existing model was used to choose either rule below. The detector shares in part A were only
used to point at folders to look at. The rule there was fixed before the frames were looked at.

**A. Empty WiSARD label files.** In some WiSARD folders an empty label file does not mean "no person". The
clearest case is 220109_Baker_Enterprise_IR_2: all 609 label files are empty, and its count.txt says 0, yet a
warm person is visible in 18 of 20 evenly spaced frames. Every labelled folder with empty labels (30 folders)
was checked. count.txt always equals the number of boxes, so it only echoes the labels. The share of empty-label
test frames with a person detection at score >= 0.5 (hituav_only / thermal_v2) was computed. 20 evenly spaced
empty-label frames per folder were looked at (all of them where a folder has fewer).
Rule: if 2 or more of those frames show a clearly visible person, that folder's empty-label frames leave the
training pool. Its frames with boxes stay.
Folders that meet it, with clear-person frames:
- 220109_Baker_Enterprise_IR_2: 18/20
- 220109_Baker_Enterprise_IR_1: 9/20
- 210924_FHL_Enterprise_IR_0404: 6/20
- 210529_Carnation_Enterprise_IR_0024: 3/4
All other folders had 0. Ambiguous shapes, not counted: warm spots in Carnation FLIR_IR_1, a round warm object by
a pond in Airfield 4/7/8, a crouched shape under trees in FHL 0565.
The existing test results are unchanged. For the record only, results/next/a5_wisard_sensitivity.json gives
WiSARD AP50 with those 408 test frames left out.

**B. Near-copy test.** The 8x8 dHash rule alone (<= 4 bits) flagged 3,064 WiSARD frames as copies of MONET.
They are different countries and cameras, so these are false matches on flat thermal frames. A pair now also
has to pass a confirmation test before it counts as a copy, for the training sets and later for POP alike.
The test was chosen by calibration only, with the script committed before it ran (scripts/next_nearcopy_calib.py):
- Positives: 500 WiSARD / MONET / HIT-UAV images, each against 5 altered versions of itself (2,500 pairs).
- Negatives: the 418,881 WiSARD x MONET pairs behind the 3,064 frames.
- Candidates: 16x16 dHash and correlation of 64x64 high-pass thumbnails.
- Setting: the threshold that keeps 99% of positives, then the candidate with the fewest negatives left.
Chosen: high-pass correlation r >= 0.4741 (aerial/near_copy.py). It keeps 99.0% of positives and leaves 192 of
the 3,064 negative frames. The 16x16 dHash at <= 32 bits kept 99.3% but left 1,714.
Note: the 8x8 step itself passes only 97.2% of the positives, mostly missing the 2% crops. The two-step test is
therefore looser than the calibration figure on cropped copies.

### Addition, 2026-12-24 (before any training, no score used): how the go / no-go is measured

The 0.93 HIT-UAV official mark counts on the whole image, because it was set against `hituav_only`'s published
whole-image 0.951. The AIResQ + MONET part (`next_new` no more than 0.03 below `next_ctrl`) counts on 320 px
tiles, the method POP will be scored with. Other versions are reported beside these and do not decide.
results/next/gonogo.json gives one "go" by this rule (scripts/next_gonogo.py).
