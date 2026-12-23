#!/usr/bin/env bash
# Everything still needed, on Narval. Dry run by default (submits nothing); SUBMIT=1 submits. Finished or already submitted parts are skipped.
#  1 Gemma NLLB scoring   2 Mistral v2 scoring   3 Qwen v2: two trainings, then scoring   4 / 5 second seed of the NLLB 2x2, Mistral / Qwen
# Parts 3-5 wait for one short test job (trains 20 updates, is cut off, restarts); if it fails they are cancelled and nothing is wasted.
# PARTS="1 2 3 4 5" chooses. ACCOUNT default def-zhijing.
set -euo pipefail
K=$(cd "$(dirname "$0")" && pwd); export HERE=$SCRATCH/narval_nllb F=$SCRATCH/fir_nllb P=$SCRATCH/narval_pilot; go=${SUBMIT:-0}
D=$F/data; R=$HERE/results; L=$HERE/logs; M=$SCRATCH/multilingual-icm/assets/models; NL="own_m nllb_own_m translated_m nllb_gold_m"; mkdir -p $L $R
for f in train_ckpt.py jobs/train_ckpt.sbatch NOTE_final.md; do cmp -s $K/$f $HERE/$f || cp $K/$f $HERE/$f; done
trained() { [ -s $1/adapter_model.safetensors ] && [ -f $1/q09_train_args.json ]; }
need() { local f; for f in "$@"; do [ -s $f ] || { echo "   NOT READY, missing $f"; return 1; }; done; }
sub() { local o; if [ $go = 1 ]; then o=$(sbatch --parsable --account=${ACCOUNT:-def-zhijing} --output=$L/%x-%j.out "$@" 2>&1 | tail -1); o=${o%%;*}
    [[ $o =~ ^[0-9]+$ ]] || { echo "sbatch failed: $o" >&2; return 1; }; echo "$(date +%FT%T) $NAME $o" >> $L/SUBMITTED.txt
  else o=$(sbatch --test-only --account=${ACCOUNT:-def-zhijing} "$@" 2>&1 | grep -v NOTE | tail -1); fi; echo "$o"; }
once() { if [ $go = 1 ] && [ -f $L/submitted_$1 ] && [ "${AGAIN:-0}" != 1 ]; then echo "   already submitted ($(cat $L/submitted_$1)): check squeue; AGAIN=1 submits the missing pieces again"; return 1; fi; }
ran() { if [ $go = 1 ]; then date > $L/submitted_$1; fi; }
TESTJOB=""; testjob() { [ -z "$TESTJOB" ] || return 0; NAME="short test of restarting"; need $P/data/smoke_longest.jsonl || exit 1
  TESTJOB=$(TEST=1 STUDENT=Qwen3-14B-Base BATCH=1 MAX_LEN=2048 SEED=20261004 DATA=$P/data/smoke_longest.jsonl MATCH=$P/data/smoke_longest.jsonl OUT=$HERE/smoke/restart_$(date +%s) \
    sub --gpus-per-node=a100:4 --cpus-per-task=48 --mem=240G --time=01:00:00 --job-name=ck-test $HERE/jobs/train_ckpt.sbatch); echo "   $NAME: $TESTJOB"; }
dep=""; train() { export DATA=$1 OUT=$2 SEED=$3; NAME="train $STUDENT $(basename $2)"; if trained $2; then echo "   have $NAME"; return; fi
  testjob; NAME="train $STUDENT $(basename $2)"; local i w=(); if [ $go = 1 ]; then w=(--dependency=afterok:$TESTJOB --kill-on-invalid-dep=yes); fi
  i=$(sub "${w[@]}" --gpus-per-node=a100:4 --cpus-per-task=48 --mem=240G --time=$4 --job-name=$5 $HERE/jobs/train_ckpt.sbatch); echo "   $NAME: $i"; dep="$dep:$i"; }
score() { local n=$1 e evs="" dp=(); shift; for e in "$@"; do [ -s $R/${e#*=}.json ] || evs="$evs $D/${e%%=*}.jsonl=$R/${e#*=}.json"; done
  NAME="scoring $STUDENT $n"; if [ -z "$evs" ]; then echo "   have $NAME"; return; fi; export EVALS="$evs"
  if [ $go = 1 ] && [ -n "$dep" ]; then dp=(--dependency=afterok$dep --kill-on-invalid-dep=yes); fi
  local i; i=$(sub "${dp[@]}" --gpus-per-node=a100:2 --cpus-per-task=24 --mem=120G --time=12:00:00 --job-name=$n $HERE/jobs/eval.sbatch); echo "   $NAME: $i"; }
seed2() { export STUDENT=$1 BATCH=$2 MAX_LEN=2048 MATCH="" ADAPTERS=""; local a A=$F/adapters/$1; dep=""
  need $M/$1/config.json $D/eval_floor50.jsonl $D/eval_never16.jsonl $D/sft_{own_m,nllb_own_m,translated_m,nllb_gold_m}.jsonl || return 0; once SEED2r2_$1 || return 0
  for a in $NL; do MATCH="$MATCH $D/sft_$a.jsonl"; ADAPTERS="$ADAPTERS ${a}_s2=$A/${a}_s2"; done
  for a in $NL; do train $D/sft_$a.jsonl $A/${a}_s2 20261004 $3 $4-train; done
  score $4-eval eval_floor50=floor50_$1_nllbma_s2 eval_never16=never16_$1_nllbm_s2; ran SEED2r2_$1; }
for p in ${PARTS:-1 2 3 4 5}; do case $p in
1) G=gemma-3-12b-pt-text; echo "1. Gemma, NLLB scoring"
  need $HERE/jobs/$G.sha256 $M/$G/config.json $F/adapters/$G/{own_m,nllb_own_m,translated_m,nllb_gold_m}_s1/{adapter_model.safetensors,q09_train_args.json} || { echo "   (run setup.sh until it says ALL OK)"; continue; }
  STUDENT=$G STAGE=TRAIN bash $HERE/submit.sh 2>&1 | sed 's/^/   /' || true ;;
2) echo "2. Mistral, cleaned rerun scoring"; [ -f $HERE/submit_v2.sh ] || { echo "   NOT READY (run setup.sh until it says ALL OK)"; continue; }
  bash $HERE/submit_v2.sh 2>&1 | sed 's/^/   /' || true ;;
3) echo "3. Qwen, cleaned rerun: trainings and scoring"; export STUDENT=Qwen3-14B-Base BATCH=1 MAX_LEN=2048; A=$F/adapters/$STUDENT; dep=""
  need $M/$STUDENT/config.json $D/v2_{translated,own_unlabelled,routed}.jsonl $D/eval_floor50.jsonl $D/eval_mgsm_human.jsonl $A/translated_v2_s1/adapter_model.safetensors || { echo "   (run setup.sh until it says ALL OK)"; continue; }
  once V2TRAINr2_$STUDENT || continue; export MATCH="$D/v2_translated.jsonl $D/v2_own_unlabelled.jsonl"
  for a in own_unlabelled routed; do train $D/v2_$a.jsonl $A/${a}_v2_s1 20261003 24:00:00 nq-train; done
  export ADAPTERS="translated_s1=$A/translated_v2_s1 own_unlabelled_s1=$A/own_unlabelled_v2_s1 routed_s1=$A/routed_v2_s1"
  score nq-eval-a eval_floor50=floor50_${STUDENT}_mainv2a_s1 eval_mgsm_human=floor50_${STUDENT}_mgsmv2_s1; score nq-eval-b eval_floor50=floor50_${STUDENT}_mainv2b_s1; ran V2TRAINr2_$STUDENT ;;
4) echo "4. Mistral, second seed"; seed2 Mistral-Nemo-Base-2407 2 10:00:00 s2m ;;
5) echo "5. Qwen, second seed"; seed2 Qwen3-14B-Base 1 15:00:00 s2q ;;
*) echo "unknown part $p"; exit 1 ;; esac; done
if [ $go = 1 ]; then echo "Done. Check with: squeue -u \$USER"; else echo "dry run: nothing was submitted (start times are Slurm's guesses)"; fi
