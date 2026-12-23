#!/usr/bin/env bash
# NLLB 2x2 on Narval. Dry run by default (submits nothing); SUBMIT=1 submits. Finished trainings and results are skipped.
#   STAGE=AB     score the two finished Mistral models (own_m against nllb_own_m)   STAGE=SMOKE  20-step memory test of $STUDENT
#   STAGE=TRAIN  the missing trainings of $STUDENT, then its scoring. STUDENT=Mistral-Nemo-Base-2407 | Qwen3-14B-Base | gemma-3-12b-pt-text
# GPUS=4 (default, whole node) or GPUS=2 TIME=24:00:00. ACCOUNT default def-zhijing.
set -euo pipefail
export HERE=$(cd "$(dirname "$0")" && pwd) F=$SCRATCH/fir_nllb P=$SCRATCH/narval_pilot; export STUDENT=${STUDENT:-Mistral-Nemo-Base-2407}
STAGE=${STAGE:?AB, SMOKE or TRAIN}; GPUS=${GPUS:-4}; D=$F/data; AD=$F/adapters/$STUDENT; R=$HERE/results; mkdir -p $HERE/logs $R; ARMS="own_m nllb_own_m translated_m nllb_gold_m"
for f in $D/sft_{own_m,nllb_own_m,translated_m,nllb_gold_m}.jsonl $D/eval_floor50.jsonl $D/eval_never16.jsonl $F/code/evaluate_save.py $P/jobs/requirements_train.txt $SCRATCH/multilingual-icm/assets/models/$STUDENT/config.json; do
  [ -s $f ] || { echo "missing: $f"; exit 1; }; done
export MAX_LEN=2048 BATCH=2; case $STUDENT in Qwen*) BATCH=1;; gemma*) MAX_LEN=1024;; esac
mark=$HERE/logs/submitted_${STAGE}_$STUDENT; go=${SUBMIT:-0}
if [ $go = 1 ] && [ -f $mark ] && [ "${AGAIN:-0}" != 1 ]; then echo "already submitted ($(cat $mark)): check squeue; AGAIN=1 submits the missing parts again"; exit 1; fi
sub() { local o; if [ $go = 1 ]; then o=$(sbatch --parsable --account=${ACCOUNT:-def-zhijing} --output=$HERE/logs/%x-%j.out "$@" 2>&1 | tail -1); o=${o%%;*}; [[ $o =~ ^[0-9]+$ ]] || { echo "sbatch failed: $o" >&2; exit 1; }
  else o=$(sbatch --test-only --account=${ACCOUNT:-def-zhijing} "$@" 2>&1 | grep -v NOTE | tail -1); fi; echo "$o"; }
say() { echo "$*"; if [ $go = 1 ]; then echo "$(date +%FT%T) $*" >> $HERE/logs/SUBMITTED.txt; fi; }
tr_() { sub --gpus-per-node=a100:$1 --cpus-per-task=$((12 * $1)) --mem=$((60 * $1))G --time=$2 --job-name=$3 $HERE/jobs/train.sbatch; }
ev() { local n=$1 dp=$2 evs="" e; shift 2; for e in "$@"; do [ -s $R/${e#*=}.json ] || evs="$evs $D/${e%%=*}.jsonl=$R/${e#*=}.json"; done
  if [ -z "$evs" ]; then say "have scoring $n"; return; fi; if [ $go = 1 ] && [ -n "$dp" ]; then dp="--dependency=afterok$dp --kill-on-invalid-dep=yes"; else dp=""; fi
  e=$(EVALS="$evs" sub $dp --gpus-per-node=a100:2 --cpus-per-task=24 --mem=120G --time=${TIME_EVAL:-12:00:00} --job-name=$n $HERE/jobs/eval.sbatch); say "scoring $n $STUDENT: $e"; }
case $STAGE in
AB) export ADAPTERS="own_m_s1=$AD/own_m_s1 nllb_own_m_s1=$AD/nllb_own_m_s1"; ev nn-ab "" eval_floor50=ab_floor50_$STUDENT eval_never16=ab_never16_$STUDENT ;;
SMOKE) i=$(DATA=$P/data/smoke_longest.jsonl OUT=$HERE/smoke/$STUDENT SMOKE=1 tr_ 2 01:00:00 nn-smoke); say "memory test $STUDENT: $i" ;;
TRAIN) export MATCH="" ADAPTERS=""; d=""; for a in $ARMS; do MATCH="$MATCH $D/sft_$a.jsonl"; done
  for a in $ARMS; do o=$AD/${a}_s1; ADAPTERS="$ADAPTERS ${a}_s1=$o"; if [ -s $o/adapter_model.safetensors ] && [ -f $o/q09_train_args.json ]; then say "have $STUDENT $a"; continue; fi
    i=$(DATA=$D/sft_$a.jsonl OUT=$o tr_ $GPUS ${TIME:-12:00:00} nn-train); say "train $STUDENT $a: $i"; d="$d:$i"; done
  ev nn-eval-a "$d" eval_floor50=floor50_${STUDENT}_nllbma_s1 eval_never16=never16_${STUDENT}_nllbm_s1; ev nn-eval-b "$d" eval_floor50=floor50_${STUDENT}_nllbmb_s1 ;;
*) echo "unknown STAGE"; exit 1 ;;
esac
if [ $go = 1 ]; then date > $mark; else echo "dry run: nothing was submitted (start times are Slurm's guesses)"; fi
