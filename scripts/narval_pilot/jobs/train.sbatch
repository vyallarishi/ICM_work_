#!/usr/bin/env bash
# Pilot trainings on Narval (2 x A100 40 GB). Recipe as everywhere (r16/a32, lr 2e-4, 1 epoch, effective batch 32, seed 20261003);
# 2 examples per GPU x 8 accumulation steps instead of 4 x 4, to fit in 40 GB: same 32 examples per update.
# RUNS="<data>=<adapter dir> ..."; finished adapters are skipped. The environment is built on the node from the Alliance wheelhouse.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=a100:2
#SBATCH --mem=128G
#SBATCH --time=05:00:00
set +e
module reset >/dev/null 2>&1
module load StdEnv/2023 python/3.11 cuda
set -Eeuo pipefail
: "${PKG:?}" "${MODEL_SRC:?}" "${RUNS:?}"
virtualenv -q --no-download "$SLURM_TMPDIR/env"; source "$SLURM_TMPDIR/env/bin/activate"
pip install -q --no-index --upgrade pip; pip install -q --no-index -r "$PKG/jobs/requirements_train.txt"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$PKG/jobs/stage.sh"
for r in $RUNS; do
    data=${r%%=*}; out=${r#*=}
    if [ -s "$out/adapter_model.safetensors" ] && [ -f "$out/q09_train_args.json" ]; then echo "have $out"; continue; fi
    mkdir -p "$out"; echo "== $out"; echo "data: $(sha256sum "$data")"; date
    torchrun --standalone --nproc_per_node 2 -m icm.experiments.q09_does_the_dataset_beat_translation.train_lora --model-dir "$SLURM_TMPDIR/model" \
        --data "$data" --out "$out" --seed 20261003 --per-device-batch 2 --grad-accum 8 --max-len 2048 ${SMOKE:+--max-steps 20}
done
date; echo DONE
