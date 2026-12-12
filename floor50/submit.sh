#!/usr/bin/env bash
# 50-language round, the two self-contained axes (jobs and libraries are fir_round3's; v2 settings: same rows dropped
# in every arm, max_len 2048 where the tokenizer needs it, generation cap 2048). STAGE=
#   SIZE_SMOKE  20 training steps on the longest rows + a small evaluation, per new student size
#   SIZE        translated / own_unlabelled / routed at seed 1 for Qwen3-4B-Base and Qwen3-8B-Base -> 2 evaluations each
#               (optional larger point: STUDENTS=Qwen2.5-32B, untested, see TIME_32B)
#   GEN_SMOKE   Gemma generation, 50 problems per language; read gen_check.txt (must say GATES: PASS)
#   GEN         Gemma generation on the 50 languages + English (4 jobs; only the 26 new ones if the core-25 record
#               GEMMA25 exists) -> build arms (CPU). Then read runs/gemma_coverage.json.
#   GEN_TRAIN   after GEN's build has finished: translated / gemma_own_unlabelled and, per student, the S-routed arm
#               if the S-rule keeps at least one language native -> evaluations
# Dry run by default (sbatch --test-only); SUBMIT=1 submits. ACCOUNT, CPU_ACCOUNT, GPU_TYPE, STUDENTS, SEED, TIME_<n> adjustable.
# Adapters go to results/floor50_axes (never the main-run folder); existing adapters and results are skipped.
set -euo pipefail
export R3=${R3:-$HOME/multilingual_icm/ICM_work_/fir_round3}; F50=${F50:-$(cd "$(dirname "$0")" && pwd)}
D=$HOME/multilingual_icm/data/native_vs_sft/floor50; RUNS=$D/axes_runs; RES=$D/axes_results; INP=$F50/inputs/floor50_inputs.json
C24=$HOME/multilingual_icm/data/findings/runs_core24; S=$SCRATCH/multilingual-icm; AD=$S/results/floor50_axes; mkdir -p $RES $D/logs
ACC=${ACCOUNT:-def-zhijing}; CACC=${CPU_ACCOUNT:-$ACC}; GPU=${GPU_TYPE:-h100}; STAGE=${STAGE:?set STAGE=SIZE_SMOKE|SIZE|GEN_SMOKE|GEN|GEN_TRAIN}; SEED=${SEED:-1}
if [ "${SUBMIT:-0}" = 1 ]; then SB=(sbatch --parsable --account=$ACC --output=$D/logs/%x-%j.out); else SB=(sbatch --test-only --account=$ACC); fi
Q=Qwen3-14B-Base; M=Mistral-Nemo-Base-2407; G=gemma-3-12b-pt-text; S4=Qwen3-4B-Base; S8=Qwen3-8B-Base; S32=Qwen2.5-32B
declare -A TT=([$S4]=${TIME_4B:-08:00:00} [$S8]=${TIME_8B:-12:00:00} [$S32]=${TIME_32B:-36:00:00} [$Q]=${TIME_QWEN:-16:00:00} [$M]=${TIME_MISTRAL:-12:00:00} [$G]=${TIME_GEMMA:-12:00:00})
declare -A ML=([$S4]=2048 [$S8]=2048 [$S32]=2048 [$Q]=2048 [$M]=2048 [$G]=1024)   # max_len per tokenizer, as in the main v2 runs
sub() { local o; o=$("${SB[@]}" "$@" 2>&1 | tail -1); if [ "${SUBMIT:-0}" = 1 ] && ! [[ $o =~ ^[0-9]+$ ]]; then echo "sbatch failed: $o" >&2; exit 1; fi; echo "$o"; }
cpu() { sub --account=$CACC "$@"; }
dep() { [ "${SUBMIT:-0}" = 1 ] && [ -n "${1:-}" ] && echo "--dependency=afterok$1"; true; }
log() { [ "${SUBMIT:-0}" = 1 ] && echo "$(date +%FT%T) $*" >> $D/logs/SUBMITTED.txt; echo "$*"; }
need() { [ "${SUBMIT:-0}" != 1 ] || [ -s "$1" ] || { echo "missing $1" >&2; exit 1; }; }
langs() { python3 -c "import json,sys; print(' '.join(json.load(open('$INP'))[sys.argv[1]]))" "$1"; }
arms() {   # arms <student> <result tag> <dependency> <match files> <name=file>...: train the arms in parallel, then evaluate them together
  local st=$1 tag=$2 dep=$3 match=$4 ad="" done="" i e spec name out; shift 4
  for spec in "$@"; do
    name=${spec%%=*}; out=$AD/adapters_$st/${name}_s$SEED; need "${spec#*=}"; ad="$ad ${name}_s$SEED=$out"
    if [ -f $out/adapter_config.json ]; then log "have $st $name"; continue; fi
    i=$(STUDENT=$st DATA=${spec#*=} OUT=$out SEED=$SEED MAX_LEN=${ML[$st]} MATCH="$match" sub $(dep "$dep") --job-name=f50-train --gpus-per-node=$GPU:2 --time=${TT[$st]} $R3/jobs/train.sbatch)
    log "train $st $name s$SEED (max_len ${ML[$st]}): $i"; done="$done:$i"
  done
  for spec in "floor50=$RUNS/eval_floor50.jsonl" "mgsm_human=$C24/eval_mgsm_human.jsonl"; do
    out=$RES/${tag}_${st}_${spec%%=*}_s$SEED.json; if [ -f $out ]; then log "have $st $tag ${spec%%=*}"; continue; fi
    e=$(STUDENT=$st EVAL=${spec#*=} ADAPTERS="$ad" OUT=$out MAX_TOKENS=2048 sub $(dep "$done") --job-name=f50-eval --gpus-per-node=$GPU:1 $R3/jobs/eval.sbatch); log "eval $st $tag ${spec%%=*}: $e"
  done
}
case $STAGE in
SIZE_SMOKE)
  for f in sft_longest eval_smoke; do need $RUNS/$f.jsonl; done
  for st in ${STUDENTS:-$S4 $S8}; do
    i=$(SMOKE=1 STUDENT=$st DATA=$RUNS/sft_longest.jsonl OUT=$AD/smoke_$st SEED=$SEED MAX_LEN=${ML[$st]} sub --job-name=f50-smoke --gpus-per-node=$GPU:2 --time=01:00:00 $R3/jobs/train.sbatch); log "smoke train $st: $i"
    e=$(STUDENT=$st EVAL=$RUNS/eval_smoke.jsonl ADAPTERS="smoke=$AD/smoke_$st" OUT=$RES/smoke_$st.json MAX_TOKENS=2048 sub $(dep ":$i") --job-name=f50-smoke-eval --gpus-per-node=$GPU:1 --time=01:00:00 $R3/jobs/eval.sbatch); log "smoke eval $st: $e"
  done ;;
SIZE)
  for st in ${STUDENTS:-$S4 $S8}; do
    arms $st size "" "$RUNS/sft_translated.jsonl $RUNS/sft_own_unlabelled.jsonl" translated=$RUNS/sft_translated.jsonl own_unlabelled=$RUNS/sft_own_unlabelled.jsonl routed=$RUNS/sft_routed.jsonl
  done ;;
GEN_SMOKE)
  g=$(MODEL=$G NAME=gemma-f50-smoke50-mt8 MIN_TOKENS=8 LIMIT_PER_LANGUAGE=50 LANGUAGES="$(langs new26)" sub --job-name=f50-gen --gpus-per-node=$GPU:4 --time=03:00:00 $R3/jobs/gen.sbatch)
  log "gemma gen smoke: $g (then read $S/results/gemma-f50-smoke50-mt8/gen_check.txt)" ;;
GEN)
  GEMMA25=${GEMMA25:-$S/results/gemma3-12b-core25-7473-mt8}; ROOT=$S/results/gemma-f50-7473-mt8; key=languages; link=""
  if [ -d $GEMMA25/final/pooled/generated ]; then key=new26; link="ln -sf $GEMMA25/final/pooled/generated/*.jsonl $ROOT/final/pooled/generated/;"; echo "reusing the core-25 Gemma record $GEMMA25"
  else echo "no core-25 Gemma record at $GEMMA25 (set GEMMA25=<path> to reuse one): generating all 51 languages"; fi
  read -r -a L <<<"$(langs $key)"; P=${PARTS:-4}; dep=""
  for ((p = 0; p < P; p++)); do
    part=""; for ((k = p; k < ${#L[@]}; k += P)); do part="$part ${L[$k]}"; done
    g=$(MODEL=$G NAME=gemma-f50-7473-mt8-p$p MIN_TOKENS=8 STRICT_GATES=1 LANGUAGES="${part# }" sub --job-name=f50-gen --gpus-per-node=$GPU:4 $R3/jobs/gen.sbatch); log "gemma gen part $p (${part# }): $g"; dep="$dep:$g"
    link="$link ln -sf $ROOT-p$p/final/pooled/generated/*.jsonl $ROOT/final/pooled/generated/;"
  done
  need $RUNS/sft_translated.jsonl
  b=$(CMD="mkdir -p $ROOT/final/pooled/generated; $link python $R3/lib/build_gen_sets.py $ROOT gemma $RUNS $INP $RUNS languages" cpu $(dep "$dep") --job-name=f50-build --mem=96G $R3/jobs/cpu.sbatch); log "build gemma arms: $b (then: STAGE=GEN_TRAIN)" ;;
GEN_TRAIN)
  need $RUNS/gemma_coverage.json
  for st in ${STUDENTS:-$Q $M $G}; do
    extra=""
    if [ -s $RUNS/gemma_coverage.json ]; then
      n=$(python3 -c "import json,sys; print(sum(v=='own' for v in json.load(open('$RUNS/gemma_coverage.json'))['routes'][sys.argv[1]].values()))" $st)
      if [ "$n" -gt 0 ]; then extra="gemma_s_routed=$RUNS/sft_gemma_s_routed_$st.jsonl"; echo "$st: S-rule keeps $n languages native"; else log "$st: S-rule routes every language to translated; the S-routed arm equals the translated arm (not trained)"; fi
    fi
    arms $st gemmagen "" "$RUNS/sft_translated.jsonl $RUNS/sft_gemma_own_unlabelled.jsonl" translated=$RUNS/sft_translated.jsonl gemma_own_unlabelled=$RUNS/sft_gemma_own_unlabelled.jsonl $extra
  done ;;
*) echo "unknown STAGE $STAGE" >&2; exit 1 ;;
esac
[ "${SUBMIT:-0}" = 1 ] || echo "dry run only (nothing submitted). Submit with: SUBMIT=1 STAGE=$STAGE bash $0"
