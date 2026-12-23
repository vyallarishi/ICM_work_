#!/usr/bin/env bash
# One LoRA training (recipe unchanged: r16/a32, lr 2e-4, 1 epoch, 32 examples per update, seed 20261003). STUDENT DATA OUT MAX_LEN BATCH [MATCH] [SMOKE=1]
#SBATCH --nodes=1 --ntasks=1
set +e; module reset >/dev/null 2>&1; module load StdEnv/2023 python/3.11 cuda; set -Eeuo pipefail
: "${HERE:?}" "${F:?}" "${P:?}" "${STUDENT:?}" "${DATA:?}" "${OUT:?}" "${MAX_LEN:?}" "${BATCH:?}"
if [ -s $OUT/adapter_model.safetensors ] && [ -f $OUT/q09_train_args.json ]; then echo "have $OUT"; exit 0; fi
virtualenv -q --no-download $SLURM_TMPDIR/env; source $SLURM_TMPDIR/env/bin/activate
pip install -q --no-index --upgrade pip; pip install -q --no-index -r $P/jobs/requirements_train.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; source $HERE/jobs/stage.sh
N=$(nvidia-smi -L | wc -l); ACC=$((32 / (N * BATCH))); [ $((ACC * N * BATCH)) = 32 ] || { echo "$N GPUs x $BATCH does not divide 32" >&2; exit 1; }
MA=""; for f in ${MATCH:-}; do [ -s $f ] || { echo "missing $f" >&2; exit 1; }; MA="$MA --match $f"; done
mkdir -p $OUT; echo "== $OUT | $N GPUs x $BATCH x $ACC | max_len $MAX_LEN"; sha256sum $DATA; date
( while sleep 60; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' '; echo; done ) > $HERE/logs/gpu-$SLURM_JOB_ID.txt 2>&1 & W=$!; trap "kill $W 2>/dev/null || true" EXIT
torchrun --standalone --nproc_per_node $N -m icm.experiments.q09_does_the_dataset_beat_translation.train_lora --model-dir $SLURM_TMPDIR/model \
  --data $DATA --out $OUT --seed 20261003 --per-device-batch $BATCH --grad-accum $ACC --max-len $MAX_LEN $MA ${SMOKE:+--max-steps 20}
date; echo DONE
