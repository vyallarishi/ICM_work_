#!/usr/bin/env bash
# Base model + the given adapters on one test file (greedy, exact match, cap 2,048 tokens; texts saved). 1 x A100 40 GB.
# ADAPTERS="name=<dir> ..."  EVAL=<jsonl>  OUT=<result json>  [LIMIT=<problems per language, for the test>]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=120G
#SBATCH --time=12:00:00
set +e
module reset >/dev/null 2>&1
module load StdEnv/2023 gcc cuda opencv/4.13.0 python/3.11 arrow
set -Eeuo pipefail
: "${PKG:?}" "${MODEL_SRC:?}" "${ADAPTERS:?}" "${EVAL:?}" "${OUT:?}"
if [ -s "$OUT" ]; then echo "have $OUT"; exit 0; fi
virtualenv -q --no-download "$SLURM_TMPDIR/env"; source "$SLURM_TMPDIR/env/bin/activate"
pip install -q --no-index --upgrade pip; pip install -q --no-index -r "$PKG/jobs/requirements_eval.txt"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
source "$PKG/jobs/stage.sh"
ARGS=""; for a in $ADAPTERS; do [ -s "${a#*=}/adapter_model.safetensors" ] || { echo "missing adapter $a" >&2; exit 1; }; ARGS="$ARGS --adapter $a"; done
python -u "$PKG/code/evaluate_save.py" $ARGS --model-dir "$SLURM_TMPDIR/model" --eval "$EVAL" --out "$OUT" --max-tokens 2048 ${LIMIT:+--limit-per-lang $LIMIT}
date; echo DONE
