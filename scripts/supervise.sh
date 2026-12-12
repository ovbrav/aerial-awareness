#!/bin/zsh
# supervise.sh <name> <data-dir-name>
# Runs aerial.train_core and restarts it from the newest checkpoint whenever it finishes an epoch
# while holding too much memory. On the M5 Max, RF-DETR training on MPS grew to 71 GB of a 64 GB
# machine by epoch 5 and slowed ~10x from swapping; a fresh process resumes at full speed.
set -u
NAME=$1; DATA=$2
ROOT=$HOME/datasets/aerial-awareness
REPO="$HOME/Library/Mobile Documents/com~apple~CloudDocs/drone test /aerial-awareness"
PY="$HOME/Library/Mobile Documents/com~apple~CloudDocs/drone test /drone-detector/.venv-rfdetr/bin/python"
LOG=$ROOT/_logs/supervise_$NAME.log
TLOG=$ROOT/_logs/train_$NAME.log
LIMIT_KB=$((40 * 1024 * 1024))   # 40 GB resident
RUN=$ROOT/runs/$NAME
log() { print -r -- "$(date '+%F %T') $*" >> $LOG; }
newest() { ls -t $RUN/checkpoint_*.ckpt 2>/dev/null | head -1; }
cd "$REPO" || exit 1

for attempt in {1..60}; do
  resume=""; [[ -n $(newest) ]] && resume="--resume"
  log "start attempt $attempt $resume (newest: $(newest))"
  caffeinate -i "$PY" -m aerial.train_core --data $ROOT/coco/$DATA --name $NAME $resume >> $TLOG 2>&1 &
  pid=$!
  last=$(newest); killed=0
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    cur=$(newest)
    if [[ $cur != $last ]]; then
      last=$cur
      rss=$(ps -o rss= -p $(pgrep -P $pid -f aerial.train_core | head -1) 2>/dev/null | tr -d ' ')
      log "checkpoint $cur, rss=${rss:-?} KB"
      if [[ -n ${rss:-} ]] && (( rss > LIMIT_KB )); then
        log "memory over limit after checkpoint: restarting"
        pkill -TERM -P $pid; kill -TERM $pid; sleep 20; pkill -KILL -f "aerial.train_core --data $ROOT/coco/$DATA" ; killed=1
        sleep 30
      fi
    fi
  done
  wait $pid; rc=$?
  if (( killed )); then continue; fi
  if grep -q '"finished"' $RUN/run.json 2>/dev/null && (( rc == 0 )); then log "finished"; exit 0; fi
  log "exited rc=$rc without finishing; retrying in 60 s"; sleep 60
done
log "giving up after 60 attempts"; exit 1
