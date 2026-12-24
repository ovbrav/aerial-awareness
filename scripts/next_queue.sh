#!/bin/zsh
# Rescue model experiment, GPU part (DECISIONS.md, 2026-12-24 section): check 5, then the training runs
#   next_new s0, next_ctrl s0, next_new s1, next_ctrl s1, next_new s2, next_ctrl s2, next_ablA s0, next_ablB s0
#
# NOT STARTED. It does nothing until all of these hold:
#   * $ROOT/_tools/GO_next exists (created only after the build and tests are reviewed),
#   * the GPU queue is done with RUN 7: "queue_m8: QUEUE DONE" in agent-injection-guard/logs/queue.log,
#   * no E9 run is going (probes.e9_main) and no $ROOT/_tools/HOLD_next file exists.
# Resumable: a finished run (models/<name>-rfdetr-large.pth and "finished" in its run.json) is skipped,
# an unfinished one resumes from its newest checkpoint.
#
# Stops and protections (DECISIONS.md): stop and ask if a run's memory footprint passes 56 GB, a run fails
# three times, or this queue's total time passes 85 h. Like supervise2.sh, a run is restarted from its last
# checkpoint when the footprint passes 36 GB (MPS memory release); those restarts are not failures.
# Only the 2 newest per-epoch checkpoints of a run are kept (as prune_ckpt.sh); best/last .pth never touched.
set -u
ROOT=${AA_DATA:-$HOME/datasets/aerial-awareness}
REPO=${0:A:h:h}
PY=$HOME/local/venv-rfdetr/bin/python          # rfdetr 1.13.1, torch 2.15.0, torchvision 0.29.2
GQ=$HOME/Projects/agent-injection-guard/logs/queue.log
LOG=$ROOT/_logs/next_queue.log
W=$ROOT/weights/rf-detr-large-2026.pth
LIMIT_GB=36; STOP_GB=56; MAX_FAILS=3; MAX_HOURS=85
log() { print -r -- "$(date '+%F %T') $*" | tee -a $LOG; }
gb() { local m=$(top -l 1 -pid $1 -stats mem | tail -1 | tr -d ' +-'); case $m in *G) print ${m%G} ;; *) print 0 ;; esac; }
# stop <pid>: TERM, wait up to 120 s, then KILL; return only once the process is gone (never two trainings)
stop() { kill -TERM $1 2>/dev/null; for i in {1..120}; do kill -0 $1 2>/dev/null || return 0; sleep 1; done
         kill -KILL $1 2>/dev/null; while kill -0 $1 2>/dev/null; do sleep 1; done; }
# python is started directly so $! is the training process itself; caffeinate -w only keeps the Mac awake beside it
newest() { ls -t $1/checkpoint_*.ckpt(N) 2>/dev/null | head -1; }
prune() { ls -t $1/checkpoint_[0-9]*.ckpt(N) 2>/dev/null | tail -n +3 | while read f; do rm -f -- "$f"; done; }
SETTINGS=(--resolution 896 --batch 2 --grad-accum 8 --lr 1e-4 --scheduler cosine --epochs 15 --multi-scale off
          --final last_ema --clear-cache-every 200 --weights $W)

until [[ -f $ROOT/_tools/GO_next ]]; do sleep 600; done
until grep -q 'queue_m8: QUEUE DONE' $GQ 2>/dev/null; do sleep 600; done
while pgrep -f 'probes\.e9_main' >/dev/null || [[ -f $ROOT/_tools/HOLD_next ]]; do sleep 600; done
[[ $(shasum -a 256 $W | cut -c1-8) == 0f4e20e1 ]] || { log "STOP: start weights do not match 0f4e20e1"; exit 1; }
cd $REPO || exit 1
lms unload --all >/dev/null 2>&1
T0=${NEXT_T0:-$(date +%s)}; log "queue start (T0 $T0)"

train() {  # train <name> <dataset> <seed>
  local name=$1 data=$2 seed=$3 run=$ROOT/runs/$1 fails=0 pid g killed rc
  [[ -f $ROOT/models/$name-rfdetr-large.pth ]] && grep -q '"finished"' $run/run.json 2>/dev/null && { log "$name done, skipped"; return 0; }
  while true; do
    (( ($(date +%s) - T0) > MAX_HOURS * 3600 )) && { log "STOP: queue time passed $MAX_HOURS h before $name; ask"; exit 2; }
    local resume=(); [[ -n $(newest $run) ]] && resume=(--resume)
    log "$name start ${resume[*]}"
    pgrep -f 'aerial\.train_core' >/dev/null && { log "STOP: another training process is running; ask"; exit 5; }
    $PY -m aerial.train_core --data $ROOT/coco/$data --name $name --seed $seed $SETTINGS $resume \
      >> $ROOT/_logs/train_$name.log 2>&1 &
    pid=$!; caffeinate -i -w $pid & killed=0; local last=$(newest $run)
    while kill -0 $pid 2>/dev/null; do
      sleep 30
      g=$(gb $pid)
      if (( g > STOP_GB )); then
        log "STOP: $name footprint ${g} GB > $STOP_GB GB; ask"; stop $pid; exit 3
      fi
      local cur=$(newest $run)
      if [[ $cur != $last ]]; then
        last=$cur; prune $run
        if (( g > LIMIT_GB )); then
          log "$name checkpoint $cur, footprint ${g} GB > $LIMIT_GB GB: restart from it (not a failure)"
          stop $pid; killed=1
        else
          log "$name checkpoint $cur, footprint ${g} GB"
        fi
      fi
    done
    wait $pid; rc=$?
    (( killed )) && continue
    if (( rc == 0 )) && grep -q '"finished"' $run/run.json 2>/dev/null; then prune $run; log "$name finished"; return 0; fi
    fails=$((fails + 1)); log "$name exited rc=$rc without finishing (failure $fails)"
    (( fails >= MAX_FAILS )) && { log "STOP: $name failed $MAX_FAILS times; ask"; exit 4; }
    sleep 60
  done
}

# check 5: 500 steps, then the result is removed (moved aside, nothing else in runs/ is touched)
if ! grep -q 'check5 seconds_per_image' $LOG 2>/dev/null; then
  run=$ROOT/runs/next_speed; tl=$ROOT/_logs/train_next_speed.log
  pgrep -f 'aerial\.train_core' >/dev/null && { log "STOP: another training process is running; ask"; exit 5; }
  $PY -m aerial.train_core --data $ROOT/coco/next_new --name next_speed --seed 0 $SETTINGS > $tl 2>&1 &
  pid=$!; caffeinate -i -w $pid &
  until tr '\r' '\n' < $tl | grep -qE '^Epoch 0: +[0-9]+%\|[^|]*\| ?500/'; do sleep 10; kill -0 $pid 2>/dev/null || break; done
  stop $pid
  s=$(tr '\r' '\n' < $tl | grep -E '^Epoch 0: +[0-9]+%\|[^|]*\| ?(100|500)/' | python3 -c '
import re,sys
t={}
for l in sys.stdin:
    m=re.search(r"\| ?(100|500)/\d+ \[(\d+):(\d+)(?::(\d+))?", l)
    if m:
        a,b,c=int(m.group(2)),int(m.group(3)),m.group(4)
        t[m.group(1)]=a*60+b if c is None else a*3600+b*60+int(c)
print(round((t["500"]-t["100"])/400/2,4))')   # steps 100-500, 2 images per step; skips warm-up
  log "check5 seconds_per_image $s (rule: over 0.25 drops both ablations)"
  mkdir -p $ROOT/_old && mv $run $ROOT/_old/next_speed_$(date +%Y%m%d-%H%M%S)
fi
s=$(grep 'check5 seconds_per_image' $LOG | tail -1 | awk '{print $5}')

for k in 0 1 2; do
  train next_new_s$k next_new $k
  train next_ctrl_s$k next_ctrl $k
done
if python3 -c "import sys; sys.exit(0 if float('$s') <= 0.25 else 1)"; then
  train next_ablA_s0 next_ablA 0
  train next_ablB_s0 next_ablB 0
else
  log "ablations dropped: check 5 gave $s s per image (> 0.25)"
fi
log "QUEUE DONE ($(( ($(date +%s) - T0) / 3600 )) h)"
