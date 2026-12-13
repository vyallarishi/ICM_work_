#!/usr/bin/env bash
# Stage 1, the 25-language runs (core 24 + English) and the H-bars. STEP=
#   build   CPU: the translated arm and the test sets from the dataset (core 24 and all 67), and the two arms made of
#           the model's own chains (own_unlabelled, gold_filtered) from the Qwen record
#   train   per student (Qwen, Mistral): translated x 2 seeds on 4 GPUs -> evaluation `gold`;
#           own_unlabelled x 2 seeds and gold_filtered (Qwen 2 seeds, Mistral seed 1) on 2 GPUs -> evaluation `wave2`
#           (Mistral: `wave2a`).
#           Every evaluation scores the core test, MGSM human and the 42 held-out languages in one job.
#   score   CPU: agreement.py (A, S), arm_text_stats.py, score.py (the H-bars)
# Dry run by default (sbatch --test-only); SUBMIT=1 submits. STUDENTS and SEEDS ("1 2") restrict the runs.
set -euo pipefail
source "$(cd "$(dirname "$0")/../jobs" && pwd)/submit_lib.sh"
logs "$CORE/logs"; R=$CORE/results; AD=$S/results/core24; P=$PKG.s1_core25; SEEDS=${SEEDS:-1 2}
sets() { echo "$C24/eval_pipeline.jsonl=$R/core24_$1_pipeline_$2.json $C24/eval_mgsm_human.jsonl=$R/core24_$1_mgsm_human_$2.json $C24/eval_heldout.jsonl=$R/core24_$1_heldout_$2.json"; }
case ${STEP:?set STEP=build|train|score} in
build)
  b=$(CMD="python -u -m $P.build_dataset_sets --layer core24 && python -u -m $P.build_dataset_sets --layer all67" cpu --cpus-per-task=4 --mem=16G --time=01:00:00 --job-name=core24-build); log "build translated arm and test sets: $b"
  b=$(CMD="python -u -m $P.build_own_arms" cpu $(dep ":$b") --mem=64G --job-name=core24-arms); log "build own_unlabelled and gold_filtered: $b" ;;
train)
  for f in sft_translated sft_own_unlabelled sft_gold_filtered eval_pipeline eval_mgsm_human eval_heldout; do need $C24/$f.jsonl; done
  for st in ${STUDENTS:-$Q $M}; do
    d=""; ad=""
    for seed in $SEEDS; do
      i=$(NGPU=4 train $st $C24/sft_translated.jsonl $AD/adapters_$st/translated_s$seed $seed "" --cpus-per-task=32 --mem=256G --time=16:00:00 --job-name=core24-train)
      log "train $st translated s$seed: $i"; d="$d:$i"; ad="$ad translated_s$seed=$AD/adapters_$st/translated_s$seed"
    done
    e=$(evaluate $st "$ad" "$(sets $st gold)" "$d" --cpus-per-task=16 --mem=124G --time=24:00:00 --job-name=core24-eval); log "eval $st gold: $e"
    d=""; ad=""
    for arm in own_unlabelled gold_filtered; do
      for seed in $SEEDS; do
        [ "$st/$arm/$seed" = "$M/gold_filtered/2" ] && continue      # not run: Mistral's gold_filtered has seed 1 only
        i=$(train $st $C24/sft_$arm.jsonl $AD/adapters_$st/${arm}_s$seed $seed "" --job-name=core24-train)
        log "train $st $arm s$seed: $i"; d="$d:$i"; ad="$ad ${arm}_s$seed=$AD/adapters_$st/${arm}_s$seed"
      done
    done
    tag=wave2; [ "$st" = "$M" ] && tag=wave2a   # the file names stages 3 and 6 read (Mistral's evaluation was a re-run)
    e=$(evaluate $st "$ad" "$(sets $st $tag)" "$d" --cpus-per-task=16 --mem=124G --time=24:00:00 --job-name=core24-eval); log "eval $st $tag: $e"
  done ;;
score)
  s=$(CMD="python -u -m $P.agreement && python -u -m $P.arm_text_stats && python -u -m $P.score" cpu --mem=24G --time=01:30:00 --job-name=nvs-hyp); log "agreement statistics and H-bars: $s" ;;
*) echo "unknown STEP $STEP" >&2; exit 1 ;;
esac
dry "STEP=$STEP bash $0"
