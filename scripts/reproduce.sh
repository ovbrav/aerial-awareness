#!/bin/zsh
# One command for the headline numbers. Run from the repository root on a Mac (Apple silicon, 64 GB)
# or a CUDA machine. Each step skips itself when its output already exists, so it is safe to re-run.
#
#   scripts/reproduce.sh check      # tests only (seconds; the same tests CI runs)
#   scripts/reproduce.sh data       # download public datasets and build the training/test sets
#   scripts/reproduce.sh headline   # train the 3 date-held-out fold models, score them, bootstrap, report
#   scripts/reproduce.sh eval W.pth # score one model on the official HIT-UAV split (optimistic number)
#
# Time on an M5 Max: data about 1 h (network bound), headline about 12-15 h (three trainings),
# eval about 15 min. Outputs: results/<model>/*.json, results/folds/pooled.bootstrap.json, results/HEADLINE.md
set -eu
ROOT=${AA_DATA:-$HOME/datasets/aerial-awareness}
PY=${PY:-python3}
export AA_DATA=$ROOT
THERMAL=(--resolution 896 --batch 2 --grad-accum 8 --epochs 60 --patience 10 --scheduler cosine
         --multi-scale off --skip-best 2 --clear-cache-every 200)

step=${1:-check}
case $step in
  check)
    $PY -m pytest -q tests ;;
  data)
    zsh scripts/download.sh core
    mkdir -p $ROOT/weights   # the first training downloads the public RF-DETR checkpoint here
    $PY -m aerial.build_core
    $PY -m aerial.add_official_tests
    $PY -m aerial.build_thermal ;;
  headline)
    for f in A B C; do
      W=$ROOT/models/hituav_fold$f-rfdetr-large.pth
      [[ -f $W ]] || $PY -m aerial.train_core --data $ROOT/coco/hituav_dates/fold$f --name hituav_fold$f "${THERMAL[@]}"
      [[ -f results/hituav_fold$f/fold${f}_test.dets.json.gz ]] || \
        $PY -m aerial.evaluate --weights $W --data $ROOT/coco/hituav_dates/fold$f --resolution 896 \
          --name hituav_fold$f --split fold${f}_test
      $PY -m aerial.sar_metrics results/hituav_fold$f/fold${f}_test.dets.json.gz
    done
    $PY -m aerial.bootstrap results/hituav_fold{A,B,C}/fold{A,B,C}_test.dets.json.gz --pool \
      --out results/folds/pooled.bootstrap.json
    $PY -m aerial.report ;;
  eval)
    W=${2:?give the model weights}
    N=${W:t:r}; N=${N%-rfdetr-large}
    $PY -m aerial.evaluate --weights $W --data $ROOT/coco/thermal_v1 --resolution 896 --name $N --split test_hituav_official
    $PY -m aerial.bootstrap results/$N/test_hituav_official.dets.json.gz
    $PY -m aerial.sar_metrics results/$N/test_hituav_official.dets.json.gz
    $PY -m aerial.report ;;
  *) print "unknown step: $step"; exit 2 ;;
esac
