#!/usr/bin/env bash
# Evaluation of one student: q09 evaluate.py unchanged (greedy, exact match); the base model and the given adapters
# on each test file, all arms of a comparison in one job. Per-item correctness is stored in the result file.
#     STUDENT=<model dir name> ADAPTERS="a=/path/a b=/path/b" EVALS="<test jsonl>=<result json> ..." sbatch --account=... eval.sbatch
#     optional: MAX_TOKENS=2048   generation cap (default: the evaluator's 1,024)
#SBATCH --job-name=q11-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-node=h100:1
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
set +e
module reset >/dev/null 2>&1
module load python/3.11 cuda
set -Eeuo pipefail
: "${STUDENT:?}"; : "${ADAPTERS:?}"; : "${EVALS:?}"
: "${REPO:=$HOME/multilingual_icm/ICM_work_}"; : "${SCRATCH:=$HOME/scratch}"; : "${ICM_SCRATCH_DIR:=$SCRATCH/multilingual-icm}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT=$SCRATCH/cache/vllm TRITON_CACHE_DIR=$SCRATCH/cache/triton XDG_CACHE_HOME=$SCRATCH/cache/xdg
source "${PROJECT:-$HOME}/venvs/multilingual-icm/bin/activate"
RUN=${ICM_RUN_DIR:-$HOME/multilingual_icm/data/ICM_work_/runs}; mkdir -p "$RUN"; cd "$RUN"
: "${SLURM_TMPDIR:?}"
echo "staging $STUDENT"; date
rsync -a "$ICM_SCRATCH_DIR/assets/models/$STUDENT/" "$SLURM_TMPDIR/model/"; date
ARGS=""
for pair in $ADAPTERS; do path="${pair#*=}"; [ -f "$path/adapter_config.json" ] || { echo "missing adapter $path" >&2; exit 1; }; ARGS="$ARGS --adapter $pair"; done
echo "code: $(git -C "$REPO" rev-parse HEAD 2>/dev/null)"; echo "max_tokens=${MAX_TOKENS:-1024 (default)}"; date
for pair in $EVALS; do
    mkdir -p "$(dirname "${pair#*=}")"
    python -u -m icm.experiments.q09_does_the_dataset_beat_translation.evaluate $ARGS --model-dir "$SLURM_TMPDIR/model" \
        --eval "${pair%%=*}" --out "${pair#*=}" ${MAX_TOKENS:+--max-tokens $MAX_TOKENS}
done
date; echo DONE
