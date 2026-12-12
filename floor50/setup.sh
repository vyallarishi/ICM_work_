#!/usr/bin/env bash
# Once, on a login node: check the earlier setup, unpack the 50-language v2 files, fetch the two new student sizes.
# Usage:  bash floor50/setup.sh      (expects $SCRATCH/floor50_v2.tar.zst; prints the scp line if absent)
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); [ "$(dirname "$H")" = "$HOME/multilingual_icm/ICM_work_" ] || { echo "repo must be at ~/multilingual_icm/ICM_work_"; exit 1; }
D=$HOME/multilingual_icm/data/native_vs_sft/floor50; R=$D/axes_runs; S=$SCRATCH/multilingual-icm; T=$SCRATCH/floor50_v2.tar.zst
VV=${PROJECT:-$HOME}/venvs/multilingual-icm
weights() { [ -f $S/assets/models/$1/config.json ] && ls $S/assets/models/$1/*.safetensors >/dev/null 2>&1; }
for v in multilingual-icm sm-icm; do [ -x ${PROJECT:-$HOME}/venvs/$v/bin/python ] || { echo "missing venv $v: run fir_runs/setup_runs.sh first"; exit 1; }; done
for m in Qwen3-14B-Base Mistral-Nemo-Base-2407 gemma-3-12b-pt-text; do weights $m || echo "WARNING: model $m not complete under $S/assets/models (needed for STAGE=GEN and GEN_TRAIN)"; done
[ -d $S/assets/datasets/gsm8k-106 ] || echo "WARNING: $S/assets/datasets/gsm8k-106 not found (needed for STAGE=GEN; fir_round3/setup.sh places it)"
[ -s $HOME/multilingual_icm/data/findings/runs_core24/eval_mgsm_human.jsonl ] || { echo "missing runs_core24/eval_mgsm_human.jsonl: run fir_runs/setup_runs.sh first"; exit 1; }
[ -s $T ] || { echo "fetch the data first:  scp rvyalla@rorqual.alliancecan.ca:/scratch/rvyalla/floor50/floor50_v2.tar.zst $T"; exit 1; }
cd $SCRATCH; sha256sum -c $H/transfer/floor50.sha256
mkdir -p $R $D/axes_results $D/logs $SCRATCH/cache/{vllm,triton,xdg,hf}; zstd -dc $T | tar -C $R -xf -
cd $R; sha256sum -c --quiet $H/transfer/files.sha256; echo "50-language v2 files verified"
python3 - "$R" <<'PY'
import json, sys, collections
seen = collections.Counter()
with open(f"{sys.argv[1]}/eval_smoke.jsonl", "w", encoding="utf-8") as h:      # 4 test rows per language for the smoke evaluation
    for line in open(f"{sys.argv[1]}/eval_floor50.jsonl", encoding="utf-8"):
        l = json.loads(line)["lang"]
        if seen[l] < 4:
            h.write(line); seen[l] += 1
print("eval_smoke.jsonl:", sum(seen.values()), "rows")
PY
for m in Qwen3-4B-Base Qwen3-8B-Base; do   # needs internet and a Hugging Face login; skip with NO_MODELS=1
  if [ -n "${NO_MODELS:-}" ] || weights $m; then continue; fi
  HF_HOME=$SCRATCH/cache/hf $VV/bin/hf download Qwen/$m --local-dir $S/assets/models/$m
  weights $m || { echo "download of $m is incomplete"; exit 1; }
done
echo "setup done. Next:  STAGE=SIZE_SMOKE bash $H/submit.sh   (dry run), then SUBMIT=1 STAGE=SIZE_SMOKE bash $H/submit.sh"
