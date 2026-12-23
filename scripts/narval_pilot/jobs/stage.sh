# sourced by both jobs: copies the model to the node's own disk; CHECK_MODEL=1 compares it with Rorqual's checksums
: "${SLURM_TMPDIR:?}"; export PYTHONPATH="$PKG/code${PYTHONPATH:+:$PYTHONPATH}" ICM_RUN_DIR="$SLURM_TMPDIR/runs" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$SLURM_TMPDIR/cache/triton XDG_CACHE_HOME=$SLURM_TMPDIR/cache/xdg VLLM_CACHE_ROOT=$SLURM_TMPDIR/cache/vllm HF_HOME=$SLURM_TMPDIR/cache/hf
mkdir -p "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT" "$HF_HOME" "$ICM_RUN_DIR"
echo "staging model"; date; rsync -a --exclude='consolidated*' --exclude='.cache' "$MODEL_SRC/" "$SLURM_TMPDIR/model/"; date
if [ "${CHECK_MODEL:-0}" = 1 ]; then ( cd "$SLURM_TMPDIR/model" && sha256sum -c --quiet "$PKG/jobs/model.sha256" ) && echo "model identical to Rorqual's" || { echo "MODEL FILES DIFFER" >&2; exit 1; }; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "pre-registration: $(sha256sum "$PKG/PREREG_pilot.md")"
