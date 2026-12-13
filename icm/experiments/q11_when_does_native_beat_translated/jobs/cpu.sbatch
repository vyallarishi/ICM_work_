#!/usr/bin/env bash
# CPU step of any stage: runs $CMD with the repository on PYTHONPATH and the evaluation environment's python.
#     CMD="python -m icm.experiments.q11_when_does_native_beat_translated.<stage>.<script>" sbatch --account=... cpu.sbatch
#SBATCH --job-name=q11-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -Eeuo pipefail
module reset >/dev/null 2>&1 || true
module load python/3.11 arrow 2>/dev/null || module load python/3.11
: "${REPO:=$HOME/multilingual_icm/ICM_work_}"; : "${SCRATCH:=$HOME/scratch}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 XDG_CACHE_HOME=$SCRATCH/cache/xdg
source "${PROJECT:-$HOME}/venvs/multilingual-icm/bin/activate"
echo "code: $(git -C "$REPO" rev-parse HEAD 2>/dev/null)"
: "${CMD:?}"; echo "$CMD"; date; eval "$CMD"; date; echo DONE
