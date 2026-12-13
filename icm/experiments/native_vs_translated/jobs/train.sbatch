#!/usr/bin/env bash
# LoRA fine-tuning of one student on one training file. The recipe is the same in every stage (q09 train_lora.py:
# r16/a32, lr 2e-4, 1 epoch, effective batch 32, seed 20261002+SEED), model staged to node-local disk.
#     STUDENT=<model dir name> DATA=<sft jsonl> OUT=<adapter dir> SEED=1 sbatch --account=... train.sbatch
#     optional: MAX_LEN=2048    token limit of an example (default: the trainer's 1,024); longer examples are dropped
#               MATCH="<file> <file>"   an id too long in any of these files is dropped from this file too
#               NGPU=4 (default 2; request the same number with --gpus-per-node), SMOKE=1 (20 steps)
#SBATCH --job-name=nvt-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=h100:2
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
set +e
module reset >/dev/null 2>&1
module load python/3.11 cuda
set -Eeuo pipefail
: "${STUDENT:?}"; : "${DATA:?}"; : "${OUT:?}"; : "${SEED:?}"
: "${REPO:=$HOME/multilingual_icm/ICM_work_}"; : "${SCRATCH:=$HOME/scratch}"; : "${ICM_SCRATCH_DIR:=$SCRATCH/multilingual-icm}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=$SCRATCH/cache/triton XDG_CACHE_HOME=$SCRATCH/cache/xdg
source "${PROJECT:-$HOME}/venvs/sm-icm/bin/activate"
mkdir -p "$OUT"; : "${SLURM_TMPDIR:?}"
# stage the model on node-local disk: lazy reads straight from the parallel filesystem can crawl
echo "staging $STUDENT"; date
rsync -a "$ICM_SCRATCH_DIR/assets/models/$STUDENT/" "$SLURM_TMPDIR/model/"; date
echo "code: $(git -C "$REPO" rev-parse HEAD 2>/dev/null)"; echo "data: $(sha256sum "$DATA")"
MARGS=""; for f in ${MATCH:-}; do [ -s "$f" ] || { echo "missing match file $f" >&2; exit 1; }; MARGS="$MARGS --match $f"; done
echo "max_len=${MAX_LEN:-1024 (default)} match:${MARGS:- none}"
# effective batch 32 on any GPU count: per-device batch 4 x gradient accumulation x GPUs
NGPU=${NGPU:-2}; [ $((32 % (4 * NGPU))) -eq 0 ] || { echo "NGPU=$NGPU does not divide 32/4" >&2; exit 1; }
echo "[train] $NGPU GPU(s), grad-accum $((8 / NGPU)), effective batch 32"
torchrun --standalone --nproc_per_node $NGPU -m icm.experiments.q09_does_the_dataset_beat_translation.train_lora \
    --model-dir "$SLURM_TMPDIR/model" --data "$DATA" --out "$OUT" --seed $((20261002 + SEED)) --grad-accum $((8 / NGPU)) \
    ${MAX_LEN:+--max-len $MAX_LEN} $MARGS ${SMOKE:+--max-steps 20}
date; echo DONE
