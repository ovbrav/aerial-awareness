#!/bin/zsh
# Runs after the core_v1 training (autostart.sh) exits:
#   1. evaluate core_v1            2. train core_v1_tierA (license-clean thermal model) and evaluate it
#   3. train hituav_only and evaluate it on BIRDSAI as a true outside test
# Each training step resumes if its run folder already has checkpoints. Log: _logs/queue.log
set -u
ROOT=$HOME/datasets/aerial-awareness
REPO="$HOME/Library/Mobile Documents/com~apple~CloudDocs/drone test /aerial-awareness"
PY="$HOME/Library/Mobile Documents/com~apple~CloudDocs/drone test /drone-detector/.venv-rfdetr/bin/python"
LOG=$ROOT/_logs/queue.log
log() { print -r -- "$(date '+%F %T') $*" >> $LOG; }
cd "$REPO" || exit 1

log "armed: waiting for core_v1 training to finish"
while pgrep -f "_tools/autostart.sh" >/dev/null || pgrep -f "aerial.train_core" >/dev/null; do sleep 120; done

evaluate() {  # evaluate <name> <data>
  local W=$ROOT/models/$1-rfdetr-large.pth D=$ROOT/coco/$2
  [[ -f $W ]] || { log "no weights for $1, skipping evaluation"; return; }
  log "evaluate $1"
  for args in "--split test_hituav_official" "--split test_hituav_official --tile 352" \
              "--split test_thermal" "--split test_thermal --tile 352"; do
    caffeinate -i "$PY" -W ignore -m aerial.evaluate --weights $W --data $D --name $1 ${=args} >> $ROOT/_logs/eval_$1.log 2>&1 \
      || log "FAIL evaluate $1 $args"
  done
  if [[ -d $D/test_traffic ]]; then
    for args in "--split test_traffic" "--split test_traffic --tile 704"; do
      caffeinate -i "$PY" -W ignore -m aerial.evaluate --weights $W --data $D --name $1 ${=args} >> $ROOT/_logs/eval_$1.log 2>&1 \
        || log "FAIL evaluate $1 $args"
    done
  fi
  caffeinate -i "$PY" -W ignore -m aerial.persistence --weights $W --name $1 >> $ROOT/_logs/eval_$1.log 2>&1 || log "FAIL persistence $1"
  log "evaluated $1"
}

train() {  # train <name> <data>
  local resume=""
  ls $ROOT/runs/$1/checkpoint_*.ckpt >/dev/null 2>&1 && resume="--resume"
  log "train $1 $resume"
  caffeinate -i "$PY" -m aerial.train_core --data $ROOT/coco/$2 --name $1 $resume >> $ROOT/_logs/train_$1.log 2>&1
  log "train $1 exited rc=$?"
}

evaluate core_v1 core_v1
train core_v1_tierA core_v1_tierA
evaluate core_v1_tierA core_v1_tierA
train hituav_only hituav_only
evaluate hituav_only hituav_only
log "QUEUE DONE"
