#!/usr/bin/env bash
# Scores the cleaned rerun (v2: translated, own_unlabelled, routed; PREREG addendum 2026-12-12) on Narval. No training.
# Dry run by default (submits nothing); SUBMIT=1 submits. STUDENT default Mistral-Nemo-Base-2407. Finished results are skipped.
#   job a: v2 and first-round models together on the 51 languages, then v2 on MGSM   job b: v2 again (run-to-run noise)
set -euo pipefail
export HERE=$(cd "$(dirname "$0")" && pwd) F=$SCRATCH/fir_nllb P=$SCRATCH/narval_pilot STUDENT=${STUDENT:-Mistral-Nemo-Base-2407}
D=$F/data; AD=$F/adapters/$STUDENT; R=$HERE/results; mkdir -p $HERE/logs $R; go=${SUBMIT:-0}; v2=""; v1=""
for a in translated own_unlabelled routed; do for s in _v2_s1 _s1; do [ -s $AD/$a$s/adapter_model.safetensors ] || { echo "missing: $AD/$a$s"; exit 1; }; done
  v2="$v2 ${a}_s1=$AD/${a}_v2_s1"; v1="$v1 v1_${a}_s1=$AD/${a}_s1"; done
for f in $D/eval_floor50.jsonl $D/eval_mgsm_human.jsonl $F/code/evaluate_save.py $P/jobs/requirements_eval.txt $SCRATCH/multilingual-icm/assets/models/$STUDENT/config.json; do [ -s $f ] || { echo "missing: $f"; exit 1; }; done
mark=$HERE/logs/submitted_V2_$STUDENT
if [ $go = 1 ] && [ -f $mark ] && [ "${AGAIN:-0}" != 1 ]; then echo "already submitted ($(cat $mark)): check squeue; AGAIN=1 submits the missing parts again"; exit 1; fi
ev() { local n=$1 evs="" o e; export ADAPTERS="$2"; shift 2; for e in "$@"; do [ -s ${e#*=} ] || evs="$evs $e"; done
  if [ -z "$evs" ]; then echo "have $n"; return; fi; export EVALS="$evs"
  local c=(--account=${ACCOUNT:-def-zhijing} --gpus-per-node=a100:2 --cpus-per-task=24 --mem=120G --time=${TIME_EVAL:-12:00:00} --job-name=$n)
  if [ $go = 1 ]; then o=$(sbatch --parsable --output=$HERE/logs/%x-%j.out "${c[@]}" $HERE/jobs/eval.sbatch 2>&1 | tail -1); o=${o%%;*}; [[ $o =~ ^[0-9]+$ ]] || { echo "sbatch failed: $o" >&2; exit 1; }
    echo "$(date +%FT%T) scoring $n $STUDENT: $o" >> $HERE/logs/SUBMITTED.txt; else o=$(sbatch --test-only "${c[@]}" $HERE/jobs/eval.sbatch 2>&1 | grep -v NOTE | tail -1); fi; echo "scoring $n $STUDENT: $o"; }
ev nv2-eval-a "$v2$v1" $D/eval_floor50.jsonl=$R/floor50_${STUDENT}_mainv2a_s1.json $D/eval_mgsm_human.jsonl=$R/floor50_${STUDENT}_mgsmv2_s1.json
ev nv2-eval-b "$v2" $D/eval_floor50.jsonl=$R/floor50_${STUDENT}_mainv2b_s1.json
if [ $go = 1 ]; then date > $mark; else echo "dry run: nothing was submitted (start times are Slurm's guesses). To submit: SUBMIT=1 STUDENT=$STUDENT bash submit_v2.sh"; fi
