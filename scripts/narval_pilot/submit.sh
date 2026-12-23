#!/usr/bin/env bash
# Narval pilot package, 2026-12-17. Dry run by default (submits nothing); SUBMIT=1 submits. Finished parts are skipped.
#   STAGE=TEST   20 training steps on the longest examples (memory check) -> a tiny scoring with that adapter
#   STAGE=PILOT  8 short Mistral trainings (1, 4, 16, 51 languages x model/human) in 2 jobs -> one scoring job
# PAIR=own (written in the language against the dataset's translation, default) | nllb (both translated by NLLB). ACCOUNT default def-zhijing.
set -euo pipefail
export PKG=$(cd "$(dirname "$0")" && pwd); STAGE=${STAGE:?set STAGE=TEST|PILOT}; ACC=${ACCOUNT:-def-zhijing}
M=Mistral-Nemo-Base-2407; export MODEL_SRC=${MODEL_SRC:-$SCRATCH/multilingual-icm/assets/models/$M}
D=$PKG/data; AD=$PKG/adapters; R=$PKG/results; mkdir -p $PKG/logs $R
[ -s $MODEL_SRC/model-00005-of-00005.safetensors ] || { echo "model not found at $MODEL_SRC (copy it first)"; exit 1; }
if [ "${SUBMIT:-0}" = 1 ]; then SB=(sbatch --parsable); else SB=(sbatch --test-only); fi
sub() { local o; o=$("${SB[@]}" --account=$ACC --output=$PKG/logs/%x-%j.out "$@" 2>&1 | grep -v NOTE | tail -1); o=${o%%;*}
        if [ "${SUBMIT:-0}" = 1 ] && ! [[ $o =~ ^[0-9]+$ ]]; then echo "sbatch failed: $o" >&2; exit 1; fi; echo "$o"; }
dep() { if [ "${SUBMIT:-0}" = 1 ] && [ -n "${1:-}" ]; then echo "--dependency=afterok$1 --kill-on-invalid-dep=yes"; fi; }
log() { if [ "${SUBMIT:-0}" = 1 ]; then echo "$(date +%FT%T) $*" >> $PKG/logs/SUBMITTED.txt; fi; echo "$*"; }
PAIR=${PAIR:-own}; case $PAIR in own) mod=own_m; hum=translated_m;; nllb) mod=nllb_own_m; hum=nllb_gold_m;; *) echo "PAIR=own|nllb" >&2; exit 1;; esac
mark=$PKG/logs/submitted_${STAGE}_$PAIR
if [ "${SUBMIT:-0}" = 1 ] && [ -f $mark ] && [ "${AGAIN:-0}" != 1 ]; then echo "already submitted ($(cat $mark)). Check squeue; AGAIN=1 submits the missing parts again."; exit 1; fi
case $STAGE in
TEST)
  i=$(CHECK_MODEL=1 SMOKE=1 RUNS="$D/smoke_longest.jsonl=$PKG/smoke_adapter" sub --job-name=np-test --time=01:30:00 $PKG/jobs/train.sbatch); log "training test: $i"
  e=$(ADAPTERS="smoke=$PKG/smoke_adapter" EVAL=$D/eval_pilot.jsonl OUT=$R/smoke.json LIMIT=4 sub $(dep ":$i") --job-name=np-test-eval --time=01:30:00 $PKG/jobs/eval.sbatch); log "scoring test: $e" ;;
PILOT)
  d=""; ads=""
  for part in "01 51" "04 16"; do
    runs=""
    for k in $part; do for a in $mod $hum; do
      out=$AD/k${k}_${a}_s1; ads="$ads k${k}_${a}_s1=$out"; [ -s $out/adapter_model.safetensors ] && [ -f $out/q09_train_args.json ] || runs="$runs $D/pilot/k${k}_$a.jsonl=$out"; done; done
    if [ -z "$runs" ]; then log "have trainings for $part languages"; continue; fi
    i=$(RUNS="$runs" sub --job-name=np-train $PKG/jobs/train.sbatch); log "trainings for $part languages: $i"; d="$d:$i"
  done
  out=$R/pilot_${M}_${PAIR}_s1.json; if [ -s $out ]; then log "have scoring"; else e=$(ADAPTERS="$ads" EVAL=$D/eval_pilot.jsonl OUT=$out sub $(dep "$d") --job-name=np-eval $PKG/jobs/eval.sbatch); log "scoring: $e"; fi ;;
*) echo "unknown STAGE $STAGE" >&2; exit 1 ;;
esac
if [ "${SUBMIT:-0}" = 1 ]; then date > $mark; else echo "dry run: nothing was submitted. To submit:  SUBMIT=1 STAGE=$STAGE bash $0"; fi
