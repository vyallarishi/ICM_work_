# sourced by both jobs: copies the model to the node's own disk and checks it where checksums are known
: "${SLURM_TMPDIR:?}"; export PYTHONPATH="$HERE:$F/code${PYTHONPATH:+:$PYTHONPATH}" ICM_RUN_DIR=$SLURM_TMPDIR/runs HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
C=$SLURM_TMPDIR/cache; export TRITON_CACHE_DIR=$C/triton XDG_CACHE_HOME=$C/xdg VLLM_CACHE_ROOT=$C/vllm HF_HOME=$C/hf; mkdir -p $C/{triton,xdg,vllm,hf} "$ICM_RUN_DIR"
echo "staging $STUDENT"; date
rsync -a --exclude='consolidated*' --exclude='.cache' --exclude=tekken.json --exclude=params.json "$SCRATCH/multilingual-icm/assets/models/$STUDENT/" "$SLURM_TMPDIR/model/"; date
S=$HERE/jobs/$STUDENT.sha256; [ $STUDENT != Mistral-Nemo-Base-2407 ] || S=$P/jobs/model.sha256
if [ -s $S ]; then (cd "$SLURM_TMPDIR/model" && grep -vE 'tekken|params.json' $S | sha256sum -c --quiet) && echo "model identical to Rorqual's" || { echo "MODEL FILES DIFFER" >&2; exit 1; }; else echo "no checksums for $STUDENT"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "pre-registration: $(sha256sum $F/PREREG_floor50.md $HERE/NOTE_narval.md | tr '\n' ' ')"
