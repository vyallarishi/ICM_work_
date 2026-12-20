#!/usr/bin/env bash
# jobs/train.sbatch with a choice of SEED and restart files (recipe unchanged: r16/a32, lr 2e-4, 1 epoch, 32 examples per update).
# STUDENT DATA OUT MAX_LEN BATCH SEED MATCH. A crash is retried once, from the last restart file; submitting again also continues.
# TEST=1: 20 updates on the longest examples; the first attempt is stopped on purpose at update 12, the second must continue from the restart file.
#SBATCH --nodes=1 --ntasks=1
set +e; module reset >/dev/null 2>&1; module load StdEnv/2023 python/3.11 cuda; set -Eeuo pipefail
: "${HERE:?}" "${F:?}" "${P:?}" "${STUDENT:?}" "${DATA:?}" "${OUT:?}" "${MAX_LEN:?}" "${BATCH:?}" "${SEED:?}" "${MATCH:?}"
if [ -s $OUT/adapter_model.safetensors ] && [ -f $OUT/q09_train_args.json ]; then echo "have $OUT"; exit 0; fi
virtualenv -q --no-download $SLURM_TMPDIR/env; source $SLURM_TMPDIR/env/bin/activate
pip install -q --no-index --upgrade pip; pip install -q --no-index -r $P/jobs/requirements_train.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; source $HERE/jobs/stage.sh; sha256sum $HERE/NOTE_final.md
N=$(nvidia-smi -L | wc -l); ACC=$((32 / (N * BATCH))); [ $((ACC * N * BATCH)) = 32 ] || { echo "$N GPUs x $BATCH does not divide 32" >&2; exit 1; }
MA=""; for f in $MATCH; do [ -s $f ] || { echo "missing $f" >&2; exit 1; }; MA="$MA --match $f"; done
mkdir -p $OUT; echo "== $OUT | $N GPUs x $BATCH x $ACC | max_len $MAX_LEN | seed $SEED"; sha256sum $DATA; date; ok=0
if [ "${TEST:-0}" = 1 ]; then export CKPT_EVERY=5 STOP_AT=12; fi
for try in 1 2; do
  if torchrun --standalone --nproc_per_node $N $HERE/train_ckpt.py --model-dir $SLURM_TMPDIR/model --data $DATA --out $OUT \
    --seed $SEED --per-device-batch $BATCH --grad-accum $ACC --max-len $MAX_LEN $MA $([ "${TEST:-0}" != 1 ] || echo --max-steps 20); then ok=1; break; fi; echo "attempt $try failed"; date; done
[ $ok = 1 ] || exit 1
if [ "${TEST:-0}" = 1 ]; then [ $try = 2 ] && [ -s $OUT/adapter_model.safetensors ] && echo "TEST PASSED" || { echo "TEST FAILED"; exit 1; }; fi
date; echo DONE
