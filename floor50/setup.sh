#!/usr/bin/env bash
# Once, on a login node: check the earlier setup, unpack the 50-language files, fetch the two new student sizes.
# Usage:  bash floor50/setup.sh      (expects $SCRATCH/floor50.tar.zst; prints the scp line if absent)
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); [ "$(dirname "$H")" = "$HOME/multilingual_icm/ICM_work_" ] || { echo "repo must be at ~/multilingual_icm/ICM_work_"; exit 1; }
D=$HOME/multilingual_icm/data/native_vs_sft/floor50; S=$SCRATCH/multilingual-icm; T=$SCRATCH/floor50.tar.zst; J=$HOME/multilingual_icm/data/findings/jobs
VV=${PROJECT:-$HOME}/venvs/multilingual-icm
for v in multilingual-icm sm-icm; do [ -x ${PROJECT:-$HOME}/venvs/$v/bin/python ] || { echo "missing venv $v: run fir_runs/setup_runs.sh first"; exit 1; }; done
for m in Qwen3-14B-Base Mistral-Nemo-Base-2407 gemma-3-12b-pt-text; do [ -f $S/assets/models/$m/config.json ] || echo "WARNING: model $m not found under $S/assets/models (needed for STAGE=GEN)"; done
[ -d $S/assets/datasets/gsm8k-106 ] || echo "WARNING: $S/assets/datasets/gsm8k-106 not found (needed for STAGE=GEN; fir_round3/setup.sh places it)"
[ -s $HOME/multilingual_icm/data/findings/runs_core24/eval_mgsm_human.jsonl ] || { echo "missing runs_core24/eval_mgsm_human.jsonl: run fir_runs/setup_runs.sh first"; exit 1; }
[ -s $T ] || { echo "fetch the data first:  scp rvyalla@rorqual.alliancecan.ca:/scratch/rvyalla/floor50/floor50.tar.zst $T"; exit 1; }
( cd $SCRATCH && sha256sum -c $H/transfer/floor50.sha256 )
mkdir -p $D/runs $D/results $D/logs $J $SCRATCH/cache/{vllm,triton,xdg,hf}; zstd -dc $T | tar -C $D -xf -
( cd $D && sha256sum -c --quiet $H/transfer/files.sha256 ) && echo "50-language files verified"
[ -s $J/build_arms.py ] || cp $D/build_arms.py $J/build_arms.py
for m in Qwen3-8B-Base Qwen3-30B-A3B-Base; do   # needs internet and a Hugging Face login; skip with NO_MODELS=1
  [ -n "${NO_MODELS:-}" ] || [ -f $S/assets/models/$m/config.json ] && continue
  HF_HOME=$SCRATCH/cache/hf $VV/bin/hf download Qwen/$m --local-dir $S/assets/models/$m
done
echo "setup done. Next:  STAGE=SIZE_SMOKE bash $H/submit.sh   (dry run), then SUBMIT=1 STAGE=SIZE_SMOKE bash $H/submit.sh"
