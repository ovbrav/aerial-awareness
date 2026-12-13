#!/bin/zsh
# queue3 (2026-12-13): after queue2's folds, the gap-closing model frozen in DECISIONS.md.
#   1. thermal_v2 fine-tuned FROM thermal_v1: 12 epochs at lr 5e-5, 10x cut at epoch 9, thermal augmentation
#   2. the standard tests for thermal_v2
#   3. MONET stand-in only, for every model: full frame and tiles 352/320/256 (settings are picked from these)
# AIResQ and WiSARD are NOT scored here: that happens once, after the choice is written in DECISIONS.md.
set -u
ROOT=$HOME/datasets/aerial-awareness
REPO="$HOME/Library/Mobile Documents/com~apple~CloudDocs/drone test /aerial-awareness"
PY="$HOME/Library/Mobile Documents/com~apple~CloudDocs/drone test /drone-detector/.venv-rfdetr/bin/python"
LOG=$ROOT/_logs/queue.log
log() { print -r -- "$(date '+%F %T') $*" >> $LOG; }
cd "$REPO" || exit 1
log "queue3 armed: waiting for queue2 to finish"
while pgrep -f "_tools/queue2.sh" >/dev/null; do sleep 120; done
ev() {
  local W=$ROOT/models/$1-rfdetr-large.pth
  [[ -f $W ]] || { log "no weights for $1, skipping $3"; return; }
  caffeinate -i "$PY" -W ignore -m aerial.evaluate --weights $W --data $ROOT/coco/$2 --resolution 896 --name $1 --split $3 "${@:4}" \
    >> $ROOT/_logs/eval_$1.log 2>&1 || log "FAIL evaluate $1 $3 ${@:4}"
}
log "train thermal_v2"
zsh $ROOT/_tools/supervise2.sh thermal_v2 thermal_v2 --resolution 896 --batch 2 --grad-accum 8 --epochs 12 --patience 12 \
  --lr 5e-5 --scheduler step --lr-drop 9 --multi-scale off --skip-best 1 --clear-cache-every 200 --aug thermal \
  --weights $ROOT/models/thermal_v1-rfdetr-large.pth
log "train thermal_v2 exited rc=$?"
log "evaluate thermal_v2"
ev thermal_v2 thermal_v2 test_hituav_official; ev thermal_v2 thermal_v2 test_hituav_official --tile 352
ev thermal_v2 thermal_v2 test_thermal;         ev thermal_v2 thermal_v2 test_thermal --tile 352
log "evaluated thermal_v2"
for m in thermal_v2 hituav_only thermal_v1; do
  ev $m standin standin_monet
  for t in 352 320 256; do ev $m standin standin_monet --tile $t; done
done
log "STANDIN DONE"
