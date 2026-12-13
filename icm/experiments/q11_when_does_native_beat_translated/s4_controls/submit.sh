#!/usr/bin/env bash
# Stage 4, the controls on the 38-language floor set, seed 1, one chain of jobs:
#   build_controls.py (CPU)
#   -> Qwen, Mistral: random_mix / union / oracle (INCLUDE_S=1 adds s_routed) -> two evaluations (38-language test,
#      MGSM human) that also score the stage-2 translated / own_unlabelled / routed adapters, so every comparison
#      is within one evaluation
#   -> Gemma as a third student: translated / own_unlabelled / routed / random_mix -> the same two evaluations
# Then, on a login node: python -m icm.experiments.q11_when_does_native_beat_translated.s4_controls.score
# Dry run by default (sbatch --test-only); SUBMIT=1 submits.
set -euo pipefail
source "$(cd "$(dirname "$0")/../jobs" && pwd)/submit_lib.sh"
D=$NVS/fir_round3; RUNS=$D/runs; RES=$D/results; FL=$NVS/floor/runs; logs "$D/logs"
AD=$S/results/round3; FA=$S/results/floor   # FA: the seed-1 translated / own / routed adapters of stage 2
b=$(CMD="python -u -m $PKG.s4_controls.build_controls" cpu --job-name=ctrl-build); log "build controls: $b"
for st in $Q $M; do
  d=""; ad=""
  for arm in translated own_unlabelled routed; do
    [ "${SUBMIT:-0}" != 1 ] || have $FA/adapters_$st/${arm}_s1 || { echo "missing seed-1 adapter $FA/adapters_$st/${arm}_s1" >&2; exit 1; }
    ad="$ad ${arm}_s1=$FA/adapters_$st/${arm}_s1"
  done
  for arm in random_mix union oracle_$st ${INCLUDE_S:+s_routed_$st}; do
    t=12:00:00; [ "$arm" = union ] && t=24:00:00   # union has 2x the examples
    i=$(train $st $RUNS/sft_$arm.jsonl $AD/adapters_$st/${arm}_s1 1 ":$b" --time=$t --job-name=ctrl-train); log "train $st $arm s1: $i"; d="$d:$i"; ad="$ad ${arm}_s1=$AD/adapters_$st/${arm}_s1"
  done
  e=$(evaluate $st "$ad" "$FL/eval_floor.jsonl=$RES/ctrl_${st}_floor_s1.json" "$d" --job-name=ctrl-eval); log "eval $st controls floor s1: $e"
  e=$(evaluate $st "$ad" "$C24/eval_mgsm_human.jsonl=$RES/ctrl_${st}_mgsm_human_s1.json" "$d" --job-name=ctrl-eval); log "eval $st controls mgsm s1: $e"
done
d=""; ad=""
for arm in translated own_unlabelled routed random_mix; do
  f=$FL/sft_$arm.jsonl; [ "$arm" = random_mix ] && f=$RUNS/sft_$arm.jsonl
  i=$(train $G $f $AD/adapters_$G/${arm}_s1 1 ":$b" --time=16:00:00 --job-name=ctrl-train); log "train $G $arm s1: $i"; d="$d:$i"; ad="$ad ${arm}_s1=$AD/adapters_$G/${arm}_s1"
done
e=$(evaluate $G "$ad" "$FL/eval_floor.jsonl=$RES/floor_${G}_floor_s1.json" "$d" --job-name=ctrl-eval); log "eval $G floor s1: $e"
e=$(evaluate $G "$ad" "$C24/eval_mgsm_human.jsonl=$RES/floor_${G}_mgsm_human_s1.json" "$d" --job-name=ctrl-eval); log "eval $G mgsm s1: $e"
dry "bash $0"
