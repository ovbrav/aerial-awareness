#!/bin/zsh
# Waits for the drone-detector RF-DETR retrain to exit and for the merged dataset to exist,
# then starts the aerial-awareness core training. Retries once with a smaller batch on an
# out-of-memory error. Log: ~/datasets/aerial-awareness/_logs/autostart.log
set -u
ROOT=$HOME/datasets/aerial-awareness
REPO="$HOME/Library/Mobile Documents/com~apple~CloudDocs/drone test /aerial-awareness"
PY="$HOME/Library/Mobile Documents/com~apple~CloudDocs/drone test /drone-detector/.venv-rfdetr/bin/python"
LOG=$ROOT/_logs/autostart.log
TLOG=$ROOT/_logs/train_core_v1.log
log() { print -r -- "$(date '+%F %T') $*" >> $LOG; }

log "armed: waiting for retrain (rfdetr_train) to exit and core_v1/stats.json"
while pgrep -f "dronedet.rfdetr_train" >/dev/null || [[ ! -f $ROOT/coco/core_v1/stats.json ]]; do sleep 60; done
log "retrain gone and dataset ready; waiting 3 min for its GPU memory to free"
sleep 180
cd "$REPO" || exit 1
log "starting training (RF-DETR Large 704, batch 4 x accum 4)"
caffeinate -i "$PY" -m aerial.train_core >> $TLOG 2>&1
rc=$?
if (( rc != 0 )) && grep -qiE "out of memory|MPS backend out of memory|Invalid buffer size" $TLOG; then
  log "out of memory (rc=$rc); retrying with batch 2 x accum 8, resuming"
  caffeinate -i "$PY" -m aerial.train_core --batch 2 --grad-accum 8 --resume >> $TLOG 2>&1
  rc=$?
fi
log "training exited rc=$rc"
