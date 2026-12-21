#!/bin/zsh
# Aerial awareness platform: data pull, phase 1.
#   zsh scripts/download.sh          # what the headline numbers need: HIT-UAV, BIRDSAI real, VisDrone (~6 GB)
#   zsh scripts/download.sh all      # also CaBuAr, one day of ADS-B and BIRDSAI simulated (~53 GB more)
# Runs at background priority (taskpolicy -b) with a bandwidth cap so it does not
# starve the RF-DETR retrain running on the same Mac. Safe to re-run: each step
# resumes or skips when its ".done" marker exists.
set -u
ROOT=${AA_DATA:-$HOME/datasets/aerial-awareness}
what=${1:-core}
RAW=$ROOT/raw
LOG=$ROOT/_logs/download.log
RATE=${RATE:-40M}          # per-transfer cap, bytes/s
mkdir -p $RAW $ROOT/_logs
log() { print -r -- "$(date '+%F %T') $*" | tee -a $LOG; }

fetch() {  # fetch <dir> <url> [expected_bytes]
  local dir=$RAW/$1 url=$2 want=${3:-}
  local f=$dir/_dl/${url:t}
  mkdir -p $dir/_dl
  if [[ -f $f.ok ]]; then log "skip $1 ${url:t}"; return 0; fi
  log "get  $1 ${url:t}"
  [[ -n $want && -f $f && $(wc -c < $f | tr -d " ") == $want ]] || for i in 1 2 3 4 5; do
    curl -L --fail -sS -C - --limit-rate $RATE --retry 5 --retry-delay 10 -o $f $url && break
    log "retry $i ${url:t}"; sleep $((i*20))
  done
  if [[ -n $want ]] && [[ $(wc -c < $f | tr -d " ") != $want ]]; then log "FAIL size ${url:t}"; return 1; fi
  shasum -a 256 $f | tee -a $dir/_dl/SHA256SUMS >/dev/null
  touch $f.ok; log "ok   $1 ${url:t} $(du -h $f | cut -f1)"
}

unzip_to() {  # unzip_to <dir> <zipname>
  local dir=$RAW/$1 z=$RAW/$1/_dl/$2
  [[ -f $z.extracted ]] && return 0
  log "unzip $1 $2"
  unzip -q -o $z -d $dir/data && touch $z.extracted && log "unzipped $1 $2" || log "FAIL unzip $2"
}

# 1. HIT-UAV: thermal people/vehicles from drones (CC BY 4.0)
if [[ ! -f $RAW/hit-uav/.done ]]; then
  log "get  hit-uav (git)"
  rm -rf $RAW/hit-uav/repo; mkdir -p $RAW/hit-uav
  git clone -q --depth 1 https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git $RAW/hit-uav/repo \
    && touch $RAW/hit-uav/.done && log "ok   hit-uav $(du -sh $RAW/hit-uav | cut -f1)" || log "FAIL hit-uav"
fi

# 2. BIRDSAI / Conservation Drones: night thermal, humans + animals (CDLA-Permissive 1.0)
B=https://storage.googleapis.com/public-datasets-lila/conservationdrones/v01
fetch birdsai $B/conservation_drones_train_real.zip 2271707323 && unzip_to birdsai conservation_drones_train_real.zip
fetch birdsai $B/conservation_drones_test_real.zip 1761788520 && unzip_to birdsai conservation_drones_test_real.zip

# 3. VisDrone2019-DET: vehicles + pedestrians from drones (research / non-commercial terms)
U=https://github.com/ultralytics/assets/releases/download/v0.0.0
fetch visdrone $U/VisDrone2019-DET-train.zip 1549875511 && unzip_to visdrone VisDrone2019-DET-train.zip
fetch visdrone $U/VisDrone2019-DET-val.zip 81638851 && unzip_to visdrone VisDrone2019-DET-val.zip
fetch visdrone $U/VisDrone2019-DET-test-dev.zip 311251787 && unzip_to visdrone VisDrone2019-DET-test-dev.zip

if [[ $what != all ]]; then log "CORE DONE"; exit 0; fi

# 4. CaBuAr: Sentinel-2 wildfire burn scars, pre/post (CDLA-Permissive 2.0). Patched subset only.
H=https://huggingface.co/datasets/DarthReca/california_burned_areas/resolve/main
fetch cabuar $H/README.md
fetch cabuar $H/metadata.parquet 8113831
fetch cabuar $H/raw/patched/512x512.hdf5 5880491288
fetch cabuar $H/raw/patched/chabud_test.h5 667341172

# 5. ADS-B: one full day of global flight tracks from adsb.lol (ODbL 1.0)
A=https://github.com/adsblol/globe_history_2026/releases/download/v2026.12.11-planes-readsb-prod-0
fetch adsb $A/v2026.12.11-planes-readsb-prod-0.tar.aa 2000000000
fetch adsb $A/v2026.12.11-planes-readsb-prod-0.tar.ab 1833614336

# 6. BIRDSAI simulated (AirSim) thermal set, 42 GB: rare-case synthetic data. Last because it is big.
fetch birdsai $B/conservation_drones_train_simulation.zip 42222672278 && unzip_to birdsai conservation_drones_train_simulation.zip

log "PHASE1 DONE"
df -h $HOME | tail -1 | tee -a $LOG
