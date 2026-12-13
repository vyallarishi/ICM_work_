#!/usr/bin/env bash
# Stage 5, the 51-language set (50 + English), seed 1. PHASE=
#   main       build_sets.py (CPU; skipped if the training files exist) -> per student: a 20-step memory test on the
#              2,000 longest rows where the token limit is above 1,024 -> translated / own_unlabelled / routed
#              -> the main evaluation, run twice (main, main_rep2: run-to-run noise) and MGSM human
#              -> oracle build (CPU) -> oracle training -> oracle evaluation (routed + oracle in one job)
#   ctrl       per student: random_mix / union / s_routed -> controls evaluation (routed + the three)
#   translate  the two NLLB passes (GPU), each followed by its quality gate (CPU); needs PHASE=main's training files
#   nllb       per student: nllb_own / nllb_gold -> levelled evaluation (translated, own_unlabelled + the two)
# Adapters, result files and oracle data that already exist are reused, so a phase can be re-run safely.
#
# Settings of every training and evaluation of this stage:
#   - token limit of a training example per student tokenizer: 2,048 for Qwen and Mistral, 1,024 for Gemma;
#   - an example too long in translated or own_unlabelled is dropped from every arm (the trainer's --match);
#   - own_unlabelled is built with the label-free chain check (build_sets.py);
#   - generation cap of the evaluation 2,048 tokens; the main evaluation is run twice.
# ORIGINAL=1 gives the first run of this stage instead: no chain check, limit 1,024 for every student, each arm
# dropping its own over-length examples, generation cap 1,024, one main evaluation. The two kinds of run must not
# share a folder: FLOOR50_NAME=<folder name under native_vs_sft/> (default floor50) names the stage's folder, and
# the adapters go to the folder of the same name under <scratch>/results/.
# Dry run by default (sbatch --test-only); SUBMIT=1 submits. STUDENTS="Qwen3-14B-Base ..." restricts the students.
set -euo pipefail
source "$(cd "$(dirname "$0")/../jobs" && pwd)/submit_lib.sh"
export FLOOR50_NAME=${FLOOR50_NAME:-floor50}; P=$PKG.s5_floor51; HERE=$(cd "$(dirname "$0")" && pwd)
D=$NVS/$FLOOR50_NAME; RUNS=$D/runs; RES=$D/results; AD=$S/results/$FLOOR50_NAME; logs "$D/logs"
PHASE=${PHASE:?set PHASE=main|ctrl|translate|nllb}; ORIGINAL=${ORIGINAL:-0}
declare -A TT=([$Q]=${TIME_QWEN:-16:00:00} [$M]=${TIME_MISTRAL:-12:00:00} [$G]=${TIME_GEMMA:-12:00:00})   # 381k rows on 2 H100
declare -A TU=([$Q]=26:00:00 [$M]=20:00:00 [$G]=26:00:00)                                                # union: 2x rows
if [ "$ORIGINAL" = 1 ]; then BUILD="--original"; MATCH=""; CAP=""; REPEATS="main"; for st in $Q $M $G; do ML[$st]=""; done
else BUILD=""; MATCH="$RUNS/sft_translated.jsonl $RUNS/sft_own_unlabelled.jsonl"; CAP=2048; REPEATS="main main_rep2"; fi
if [ -s $RUNS/coverage50.json ]; then   # the folder's training files must have been built with the same rule
  python3 -c "import json, sys; sys.exit(bool(json.load(open(sys.argv[1])).get('chain_check')) == (sys.argv[2] == '1'))" $RUNS/coverage50.json "$ORIGINAL" || {
    echo "$RUNS holds training files of the other kind of run (ORIGINAL=1 or not): choose another folder with FLOOR50_NAME=<name>" >&2; exit 1; }
fi
ad() { echo " ${2}_s1=$AD/adapters_$1/${2}_s1"; }
# arms <student> <dependency> <arm>...: train the arms whose adapter is missing; sets DEP (new job ids) and ADS (name=path pairs of all)
arms() { local st=$1 d=$2 arm t i; shift 2; DEP=""; ADS=""
  for arm in "$@"; do t=${TT[$st]}; [ "$arm" = union ] && t=${TU[$st]}
    if have $AD/adapters_$st/${arm}_s1; then log "have $st $arm"
    else i=$(MAX_LEN=${ML[$st]} MATCH="$MATCH" train $st $RUNS/sft_$arm.jsonl $AD/adapters_$st/${arm}_s1 1 "$d" --time=$t --job-name=f50-train)
      log "train $st $arm (max_len ${ML[$st]:-1024}${MATCH:+, matched}): $i"; DEP="$DEP:$i"; fi
    ADS="$ADS$(ad $st $arm)"; done; }
# ev <student> <result tag> <test file> <adapters> <dependency>: one evaluation unless its result exists; sets E (job id or empty)
ev() { local out=$RES/floor50_$1_$2_s1.json; E=""
  if [ -f $out ]; then log "have $1 $2 evaluation"; return; fi
  E=$(MAX_TOKENS=$CAP evaluate $1 "$4" "$3=$out" "$5" --job-name=f50-eval); log "eval $1 $2: $E"; }

log "phase $PHASE${BUILD:+ (original settings)}; code $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
b=""
case $PHASE in
main)
  if [ -s $RUNS/coverage50.json ]; then log "have the training files"
  else b=$(CMD="python -u -m $P.build_sets $BUILD" cpu --time=03:00:00 --mem=64G --job-name=f50-build); log "build 51-language sets: $b"; b=":$b"; fi ;;
*) need $RUNS/coverage50.json; need $RUNS/eval_floor50.jsonl ;;
esac
if [ "$PHASE" = translate ]; then
  for src in own gold; do
    t=$(SRC=$src sub --gpus-per-node=$GPU:1 --job-name=f50-nllb-$src "$HERE/nllb_translate.sbatch"); log "nllb pass ($src): $t"
    f=$(CMD="python -u -m $P.nllb_filter $src" cpu $(dep ":$t") --job-name=f50-filter-$src); log "nllb quality gate ($src): $f"
  done
fi
for st in ${STUDENTS:-$Q $M $G}; do
  case $PHASE in
  main)
    d="$b"
    if [ "${ML[$st]:-1024}" -gt 1024 ] && ! have $AD/smoke_$st; then
      s=$(SMOKE=1 MAX_LEN=${ML[$st]} train $st $RUNS/sft_longest.jsonl $AD/smoke_$st 1 "$b" --time=01:00:00 --job-name=f50-smoke)
      log "memory test $st (2,000 longest rows, max_len ${ML[$st]}): $s"; d="$b:$s"
    fi
    arms $st "$d" translated own_unlabelled routed; mdep=$DEP; mad=$ADS; em=""
    for tag in $REPEATS; do ev $st $tag $RUNS/eval_floor50.jsonl "$mad" "$mdep"; [ $tag = main ] && em=$E; done
    ev $st mgsm_human $C24/eval_mgsm_human.jsonl "$mad" "$mdep"
    if [ -s $RUNS/sft_oracle_$st.jsonl ]; then ob=""; log "have $st oracle data"
    else ob=$(CMD="python -u -m $P.build_oracle $st" cpu $(dep "${em:+:$em}") --job-name=f50-oracle-build); log "build oracle $st: $ob"; fi
    arms $st "${ob:+:$ob}" oracle_$st
    ev $st oracle $RUNS/eval_floor50.jsonl "$(ad $st routed)$ADS" "$DEP$mdep" ;;
  ctrl|nllb)
    for a in translated own_unlabelled routed; do [ "${SUBMIT:-0}" != 1 ] || have $AD/adapters_$st/${a}_s1 || { echo "$st $a adapter missing: run PHASE=main first" >&2; exit 1; }; done ;;&
  ctrl)
    for f in sft_random_mix sft_union sft_s_routed_$st; do need $RUNS/$f.jsonl; done
    arms $st "" random_mix union s_routed_$st
    ev $st ctrl $RUNS/eval_floor50.jsonl "$(ad $st routed)$ADS" "$DEP" ;;
  nllb)
    need $RUNS/sft_nllb_own.jsonl; need $RUNS/sft_nllb_gold.jsonl; need $RUNS/nllb_own_filter.json; need $RUNS/nllb_gold_filter.json
    arms $st "" nllb_own nllb_gold
    ev $st nllb $RUNS/eval_floor50.jsonl "$(ad $st translated)$(ad $st own_unlabelled)$ADS" "$DEP" ;;
  translate) ;;
  *) echo "unknown PHASE $PHASE" >&2; exit 1 ;;
  esac
done
dry "PHASE=$PHASE bash $0   (STUDENTS=\"...\" to restrict)"
