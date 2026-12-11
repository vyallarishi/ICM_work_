#!/usr/bin/env bash
# 50-language round, the two self-contained axes (jobs and libraries are fir_round3's, unchanged recipe). STAGE=
#   SIZE_SMOKE  20 training steps per new student size (memory/time check)
#   SIZE        translated / own_unlabelled / routed at seed 1 for Qwen3-8B-Base and Qwen3-30B-A3B-Base -> 2 evaluations each
#   GEN_SMOKE   Gemma generation, 50 problems per language; read gen_check.txt (must say GATES: PASS)
#   GEN         Gemma generation on the 50 languages + English (4 jobs; only the 26 new ones if the core-25 record
#               GEMMA25 exists) -> build arms (CPU) -> translated / gemma_own_unlabelled / gemma_routed for 3 students -> evaluations
# Dry run by default (sbatch --test-only); SUBMIT=1 submits. ACCOUNT, CPU_ACCOUNT, GPU_TYPE, STUDENTS, SEED, TIME_<n> adjustable.
set -euo pipefail
export R3=${R3:-$HOME/multilingual_icm/ICM_work_/fir_round3}; F50=${F50:-$(cd "$(dirname "$0")" && pwd)}
D=$HOME/multilingual_icm/data/native_vs_sft/floor50; RUNS=$D/runs; RES=$D/results; INP=$F50/inputs/floor50_inputs.json
C24=$HOME/multilingual_icm/data/findings/runs_core24; S=$SCRATCH/multilingual-icm; AD=$S/results/floor50; mkdir -p $RES $D/logs
ACC=${ACCOUNT:-def-zhijing}; CACC=${CPU_ACCOUNT:-$ACC}; GPU=${GPU_TYPE:-h100}; STAGE=${STAGE:?set STAGE=SIZE_SMOKE|SIZE|GEN_SMOKE|GEN}; SEED=${SEED:-1}
if [ "${SUBMIT:-0}" = 1 ]; then SB=(sbatch --parsable --account=$ACC --output=$D/logs/%x-%j.out); else SB=(sbatch --test-only --account=$ACC); fi
Q=Qwen3-14B-Base; M=Mistral-Nemo-Base-2407; G=gemma-3-12b-pt-text; S8=Qwen3-8B-Base; S30=Qwen3-30B-A3B-Base
declare -A TT=([$S8]=${TIME_8B:-12:00:00} [$S30]=${TIME_30B:-24:00:00} [$Q]=${TIME_QWEN:-16:00:00} [$M]=${TIME_MISTRAL:-12:00:00} [$G]=${TIME_GEMMA:-12:00:00})
sub() { "${SB[@]}" "$@" 2>&1 | tail -1; }
cpu() { sub --account=$CACC "$@"; }
dep() { [ "${SUBMIT:-0}" = 1 ] && [ -n "${1:-}" ] && echo "--dependency=afterok$1"; true; }
train() { local st=$1 data=$2 name=$3 dep=${4:-}; STUDENT=$st DATA=$data OUT=$AD/adapters_$st/${name}_s$SEED SEED=$SEED sub $(dep "$dep") --job-name=f50-train --gpus-per-node=$GPU:2 --time=${TT[$st]} $R3/jobs/train.sbatch; }
evaluate() { local st=$1 ev=$2 adapters=$3 out=$4 dep=${5:-}; STUDENT=$st EVAL=$ev ADAPTERS="$adapters" OUT=$out sub $(dep "$dep") --job-name=f50-eval --gpus-per-node=$GPU:1 $R3/jobs/eval.sbatch; }
log() { [ "${SUBMIT:-0}" = 1 ] && echo "$(date +%FT%T) $*" >> $D/logs/SUBMITTED.txt; echo "$*"; }
need() { [ "${SUBMIT:-0}" != 1 ] || [ -n "${SKIPNEED:-}" ] || [ -s "$1" ] || { echo "missing $1 (run floor50/setup.sh)" >&2; exit 1; }; }
langs() { python3 -c "import json,sys; print(' '.join(json.load(open('$INP'))[sys.argv[1]]))" "$1"; }
arms() {   # arms <student> <result tag> <dependency> <name=file>...: train every arm, then evaluate them together on both test sets
  local st=$1 tag=$2 dep=$3 ad="" i e spec; shift 3
  for spec in "$@"; do need "${spec#*=}"; i=$(train $st ${spec#*=} ${spec%%=*} "$dep"); log "train $st ${spec%%=*} s$SEED: $i"; dep="$dep:$i"; ad="$ad ${spec%%=*}_s$SEED=$AD/adapters_$st/${spec%%=*}_s$SEED"; done
  e=$(evaluate $st $RUNS/eval_floor50.jsonl "$ad" $RES/${tag}_${st}_floor50_s$SEED.json "$dep"); log "eval $st $tag floor50: $e"
  e=$(evaluate $st $C24/eval_mgsm_human.jsonl "$ad" $RES/${tag}_${st}_mgsm_human_s$SEED.json "$dep"); log "eval $st $tag mgsm: $e"
}
case $STAGE in
SIZE_SMOKE)
  for st in ${STUDENTS:-$S8 $S30}; do
    i=$(SMOKE=1 STUDENT=$st DATA=$RUNS/sft_routed.jsonl OUT=$AD/smoke_$st SEED=$SEED sub --job-name=f50-smoke --gpus-per-node=$GPU:2 --time=01:00:00 $R3/jobs/train.sbatch); log "smoke $st: $i"
  done ;;
SIZE)
  for st in ${STUDENTS:-$S8 $S30}; do
    arms $st size "" translated=$RUNS/sft_translated.jsonl own_unlabelled=$RUNS/sft_own_unlabelled.jsonl routed=$RUNS/sft_routed.jsonl
  done ;;
GEN_SMOKE)
  g=$(MODEL=$G NAME=gemma-f50-smoke50-mt8 MIN_TOKENS=8 LIMIT_PER_LANGUAGE=50 LANGUAGES="$(langs new26)" sub --job-name=f50-gen --gpus-per-node=$GPU:4 --time=03:00:00 $R3/jobs/gen.sbatch)
  log "gemma gen smoke: $g (then read $S/results/gemma-f50-smoke50-mt8/gen_check.txt)" ;;
GEN)
  GEMMA25=${GEMMA25:-$S/results/gemma3-12b-core25-7473-mt8}; ROOT=$S/results/gemma-f50-7473-mt8; key=languages; link=""
  if [ -d $GEMMA25/final/pooled/generated ]; then key=new26; link="ln -sf $GEMMA25/final/pooled/generated/*.jsonl $ROOT/final/pooled/generated/;"; echo "reusing the core-25 Gemma record $GEMMA25"; fi
  read -r -a L <<<"$(langs $key)"; P=${PARTS:-4}; dep=""
  for ((p = 0; p < P; p++)); do
    part=""; for ((k = p; k < ${#L[@]}; k += P)); do part="$part ${L[$k]}"; done
    g=$(MODEL=$G NAME=gemma-f50-7473-mt8-p$p MIN_TOKENS=8 LANGUAGES="${part# }" sub --job-name=f50-gen --gpus-per-node=$GPU:4 $R3/jobs/gen.sbatch); log "gemma gen part $p (${part# }): $g"; dep="$dep:$g"
    link="$link ln -sf $ROOT-p$p/final/pooled/generated/*.jsonl $ROOT/final/pooled/generated/;"
  done
  need $RUNS/sft_translated.jsonl
  b=$(CMD="mkdir -p $ROOT/final/pooled/generated; $link python $R3/lib/build_gen_sets.py $ROOT gemma $RUNS $INP $RUNS languages" cpu $(dep "$dep") --job-name=f50-build $R3/jobs/cpu.sbatch); log "build gemma arms: $b"
  for st in ${STUDENTS:-$Q $M $G}; do
    SKIPNEED=1 arms $st gemmagen ":$b" translated=$RUNS/sft_translated.jsonl gemma_own_unlabelled=$RUNS/sft_gemma_own_unlabelled.jsonl gemma_routed=$RUNS/sft_gemma_routed.jsonl
  done ;;
*) echo "unknown STAGE $STAGE" >&2; exit 1 ;;
esac
[ "${SUBMIT:-0}" = 1 ] || echo "dry run only (nothing submitted). Submit with: SUBMIT=1 STAGE=$STAGE bash $0"
