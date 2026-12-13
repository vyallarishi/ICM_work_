#!/usr/bin/env bash
# Stage 3, a second writer model (Gemma-3-12B chains on the core 25 languages). STEP=
#   build   CPU: agreement.py on the Gemma record, then build_sets.py (the routing is mechanical: it is not
#           inspected before the arms are built)
#   train   per student (Qwen, Mistral): gemma_own_unlabelled / gemma_routed / gemma_gold_filtered at seed SEED
#           (default 1), then one evaluation of base + the stage-1 translated adapter (seed 1) + the three new
#           adapters on the core test and MGSM human
# Then, on a login node (module names under icm.experiments.q11_when_does_native_beat_translated.s3_gemma_writer):
#   python -m ....score s1 ; python -m ....pooled_thresholds ; python -m ....bootstrap_cis
# Dry run by default (sbatch --test-only); SUBMIT=1 submits.
set -euo pipefail
source "$(cd "$(dirname "$0")/../jobs" && pwd)/submit_lib.sh"
D=$NVS/gemma; logs "$NVS/logs"; AD=$S/results/gemma_gen
case ${STEP:?set STEP=build|train} in
build)
  b=$(CMD="python -u -m $PKG.s3_gemma_writer.agreement && python -u -m $PKG.s3_gemma_writer.build_sets && sha256sum $D/runs/*.jsonl" cpu --time=01:30:00 --job-name=gemma-build); log "gemma build: $b" ;;
train)
  for f in gemma_own_unlabelled gemma_routed gemma_gold_filtered; do need $D/runs/sft_$f.jsonl; done
  for st in ${STUDENTS:-$Q $M}; do
    d=""; ad="translated_s1=$S/results/core24/adapters_$st/translated_s1"
    for arm in gemma_own_unlabelled gemma_routed gemma_gold_filtered; do
      i=$(train $st $D/runs/sft_$arm.jsonl $AD/adapters_$st/${arm}_s$SEED $SEED "" --time=10:00:00 --job-name=gemma-train)
      log "gemma train $st $arm s$SEED: $i"; d="$d:$i"; ad="$ad ${arm}_s$SEED=$AD/adapters_$st/${arm}_s$SEED"
    done
    e=$(evaluate $st "$ad" "$C24/eval_pipeline.jsonl=$D/results/gemma_${st}_pipeline_s$SEED.json $C24/eval_mgsm_human.jsonl=$D/results/gemma_${st}_mgsm_human_s$SEED.json" "$d" \
        --cpus-per-task=16 --mem=124G --time=10:00:00 --job-name=gemma-eval); log "gemma eval $st s$SEED: $e"
  done ;;
*) echo "unknown STEP $STEP" >&2; exit 1 ;;
esac
dry "STEP=$STEP bash $0"
