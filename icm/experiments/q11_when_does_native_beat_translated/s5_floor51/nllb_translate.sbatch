#!/usr/bin/env bash
# NLLB-200-3.3B: translate the English solutions (SRC=own: Qwen's English chains; SRC=gold: human solutions) into
# the 50 target languages on one H100 (nllb_translate.py; measured 42 solutions/s -> ~2.5 h per pass). Resumable.
#     SRC=own sbatch --account=... nllb_translate.sbatch        (submit.sh PHASE=translate does this, then the gate)
#     optional: BATCH, LIMIT (problems per language), LANGS (comma list), RESUME=1
#SBATCH --job-name=f50-nllb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=h100:1
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=%x-%j.out
set +e
module reset >/dev/null 2>&1
module load python/3.11 cuda
set -Eeuo pipefail
: "${SRC:?own|gold}"
: "${REPO:=$HOME/multilingual_icm/ICM_work_}"; : "${SCRATCH:=$HOME/scratch}"; : "${ICM_SCRATCH_DIR:=$SCRATCH/multilingual-icm}"
: "${ICM_DATA_DIR:=$HOME/multilingual_icm/data}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$SCRATCH/cache/triton XDG_CACHE_HOME=$SCRATCH/cache/xdg HF_HOME=$SCRATCH/cache/hf
source "${PROJECT:-$HOME}/venvs/multilingual-icm/bin/activate"
RUNS=$ICM_DATA_DIR/native_vs_sft/${FLOOR50_NAME:-floor50}/runs
echo "code: $(git -C "$REPO" rev-parse HEAD 2>/dev/null)"
: "${SLURM_TMPDIR:?}"; echo "staging model"; date
rsync -a "$ICM_SCRATCH_DIR/assets/models/nllb-200-3.3B/" "$SLURM_TMPDIR/model/"; date
python -u -m icm.experiments.q11_when_does_native_beat_translated.s5_floor51.nllb_translate --model "$SLURM_TMPDIR/model" \
    --source "$SRC" --out-dir "$RUNS" --batch ${BATCH:-128} ${LIMIT:+--limit $LIMIT} ${LANGS:+--langs $LANGS} ${RESUME:+--resume}
wc -l "$RUNS/sft_nllb_${SRC}_raw.jsonl"; sha256sum "$RUNS/sft_nllb_${SRC}_raw.jsonl"
date; echo DONE
