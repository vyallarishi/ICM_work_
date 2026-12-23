#!/usr/bin/env bash
# Base model + adapters on test files (greedy, exact match, cap 2,048 tokens, texts saved), model split over the job's GPUs.
# STUDENT ADAPTERS="name=<dir> ..." EVALS="<jsonl>=<result json> ..."; finished results are skipped.
#SBATCH --nodes=1 --ntasks=1
set +e; module reset >/dev/null 2>&1; module load StdEnv/2023 gcc cuda opencv/4.13.0 python/3.11 arrow; set -Eeuo pipefail
: "${HERE:?}" "${F:?}" "${P:?}" "${STUDENT:?}" "${ADAPTERS:?}" "${EVALS:?}"
A=""; for a in $ADAPTERS; do [ -s ${a#*=}/adapter_model.safetensors ] || { echo "missing adapter $a" >&2; exit 1; }; A="$A --adapter $a"; done
virtualenv -q --no-download $SLURM_TMPDIR/env; source $SLURM_TMPDIR/env/bin/activate
pip install -q --no-index --upgrade pip; pip install -q --no-index -r $P/jobs/requirements_eval.txt
export VLLM_WORKER_MULTIPROC_METHOD=spawn; source $HERE/jobs/stage.sh; export TP=$(nvidia-smi -L | wc -l)
for e in $EVALS; do o=${e#*=}; if [ -s $o ]; then echo "have $o"; continue; fi; echo "== $o"; date
  python -u $HERE/evaluate_tp.py $A --model-dir $SLURM_TMPDIR/model --eval ${e%%=*} --out $o --max-tokens 2048; done
date; echo DONE
