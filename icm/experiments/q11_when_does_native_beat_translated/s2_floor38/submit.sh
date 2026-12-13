#!/usr/bin/env bash
# Stage 2, the 38-language floor set. STEP=
#   build   CPU: build_sets.py (needs stage 1's files and hypotheses/agreement.json)
#   train   per student (Qwen, Mistral): translated / own_unlabelled / routed at seed SEED (default 1), then one
#           evaluation of base + the three adapters on the 38-language test and MGSM human, waiting on the trainings
# Then, on a login node: python -m icm.experiments.q11_when_does_native_beat_translated.s2_floor38.score s1
# Dry run by default (sbatch --test-only); SUBMIT=1 submits.
set -euo pipefail
source "$(cd "$(dirname "$0")/../jobs" && pwd)/submit_lib.sh"
D=$NVS/floor; logs "$NVS/logs"; AD=$S/results/floor
case ${STEP:?set STEP=build|train} in
build)
  b=$(CMD="python -u -m $PKG.s2_floor38.build_sets && sha256sum $D/runs/*.jsonl" cpu --mem=32G --time=01:00:00 --job-name=floor-build); log "floor build: $b" ;;
train)
  for f in sft_translated sft_own_unlabelled sft_routed eval_floor; do need $D/runs/$f.jsonl; done
  for st in ${STUDENTS:-$Q $M}; do
    d=""; ad=""
    for arm in translated own_unlabelled routed; do
      i=$(train $st $D/runs/sft_$arm.jsonl $AD/adapters_$st/${arm}_s$SEED $SEED "" --time=14:00:00 --job-name=floor-train)
      log "floor train $st $arm s$SEED: $i"; d="$d:$i"; ad="$ad ${arm}_s$SEED=$AD/adapters_$st/${arm}_s$SEED"
    done
    e=$(evaluate $st "$ad" "$D/runs/eval_floor.jsonl=$D/results/floor_${st}_floor_s$SEED.json $C24/eval_mgsm_human.jsonl=$D/results/floor_${st}_mgsm_human_s$SEED.json" "$d" \
        --cpus-per-task=16 --mem=124G --job-name=floor-eval); log "floor eval $st s$SEED: $e"
  done ;;
*) echo "unknown STEP $STEP" >&2; exit 1 ;;
esac
dry "STEP=$STEP bash $0"
