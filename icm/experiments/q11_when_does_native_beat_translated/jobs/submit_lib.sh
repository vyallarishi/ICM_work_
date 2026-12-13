# Sourced by every stage's submit.sh. Settings (all optional, from the environment):
#   SUBMIT=1         submit; without it every job is only checked with `sbatch --test-only` (dry run)
#   ACCOUNT          Slurm account of the GPU jobs (default rrg-zhijing); CPU_ACCOUNT of the CPU jobs (default def-zhijing)
#   GPU_TYPE         GPU type of the request (default h100)
#   ICM_DATA_DIR     small files: training sets, results, logs (default ~/multilingual_icm/data)
#   ICM_SCRATCH_DIR  large files: records, dataset, models, adapters (default $SCRATCH/multilingual-icm)
#   STUDENTS, SEED   restrict the students / choose the seed, where a stage allows it
# Paths and student names are the ones of common.py.
export REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}
export ICM_DATA_DIR=${ICM_DATA_DIR:-$HOME/multilingual_icm/data}
export ICM_SCRATCH_DIR=${ICM_SCRATCH_DIR:-${SCRATCH:-$HOME/scratch}/multilingual-icm}
NVS=$ICM_DATA_DIR/native_vs_sft; CORE=$ICM_DATA_DIR/findings; C24=$CORE/runs_core24; S=$ICM_SCRATCH_DIR
JOBS=$REPO/icm/experiments/q11_when_does_native_beat_translated/jobs; PKG=icm.experiments.q11_when_does_native_beat_translated
ACC=${ACCOUNT:-rrg-zhijing}; CACC=${CPU_ACCOUNT:-def-zhijing}; GPU=${GPU_TYPE:-h100}; SEED=${SEED:-1}
Q=Qwen3-14B-Base; M=Mistral-Nemo-Base-2407; G=gemma-3-12b-pt-text
declare -A ML=([$Q]=2048 [$M]=2048 [$G]=1024)   # token limit of a training example, per student tokenizer

# logs <dir>: job logs and the list of submitted jobs go to <dir>
logs() { LOGS=$1
  if [ "${SUBMIT:-0}" = 1 ]; then mkdir -p "$LOGS"; SB=(sbatch --parsable --account=$ACC --output=$LOGS/%x-%j.out); else SB=(sbatch --test-only --account=$ACC); fi; }
sub() { local o; o=$("${SB[@]}" "$@" 2>&1 | tail -1); if [ "${SUBMIT:-0}" = 1 ] && ! [[ $o =~ ^[0-9]+$ ]]; then echo "sbatch failed: $o" >&2; exit 1; fi; echo "$o"; }
cpu() { sub --account=$CACC "$@" "$JOBS/cpu.sbatch"; }                       # CMD="..." cpu [sbatch options]
dep() { [ "${SUBMIT:-0}" = 1 ] && [ -n "${1:-}" ] && echo "--dependency=afterok$1"; true; }   # a dry run has no job ids to depend on
log() { [ "${SUBMIT:-0}" = 1 ] && echo "$(date +%FT%T) $*" >> "$LOGS/SUBMITTED.txt"; echo "$*"; }
need() { [ "${SUBMIT:-0}" != 1 ] || [ -s "$1" ] || { echo "missing $1" >&2; exit 1; }; }
have() { [ -f "$1/adapter_config.json" ]; }                                  # have <adapter dir>
# train <student> <training file> <adapter dir> <seed> <dependency> [sbatch options]; MAX_LEN, MATCH, NGPU, SMOKE pass through
train() { local st=$1 data=$2 out=$3 seed=$4 d=$5; shift 5; STUDENT=$st DATA=$data OUT=$out SEED=$seed sub $(dep "$d") --gpus-per-node=$GPU:${NGPU:-2} "$@" "$JOBS/train.sbatch"; }
# evaluate <student> "<name=adapter dir> ..." "<test file>=<result file> ..." <dependency> [sbatch options]; MAX_TOKENS passes through
evaluate() { local st=$1 ad=$2 ev=$3 d=$4; shift 4; STUDENT=$st ADAPTERS="$ad" EVALS="$ev" sub $(dep "$d") --gpus-per-node=$GPU:1 "$@" "$JOBS/eval.sbatch"; }
dry() { [ "${SUBMIT:-0}" = 1 ] || echo "dry run only (nothing submitted). Submit with: SUBMIT=1 $*"; }
