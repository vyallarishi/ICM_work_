#!/usr/bin/env bash
# Run on a LOGIN node of the cluster:  bash job_transfer/setup.sh fir     or     bash job_transfer/setup.sh narval
# Unpacks the package into $SCRATCH and checks it. On Narval it also downloads Mistral-Nemo-Base-2407 from Hugging Face if absent
# (gated: needs a token from an account that accepted the licence). Submits nothing.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); C=${1:?say fir or narval}; : "${SCRATCH:?}"
case $C in fir) P=fir_nllb;; narval) P=narval_pilot;; *) echo "say fir or narval"; exit 1;; esac
(cd $H && grep " $C/" PARTS.sha256 | sha256sum -c --quiet) && echo "download complete"
[ -e $SCRATCH/$P ] && { echo "$SCRATCH/$P already exists: not overwritten"; exit 1; }
cat $H/$C/$P.tar.zst.part* | zstd -dc --long=27 | tar -C $SCRATCH -xf -
cd $SCRATCH/$P; sha256sum -c --quiet SHA256SUMS && echo "files OK in $SCRATCH/$P"
if [ $C = fir ]; then bash check.sh; else
  D=$SCRATCH/multilingual-icm/assets/models/Mistral-Nemo-Base-2407
  if [ ! -s $D/model-00005-of-00005.safetensors ]; then
    set +u; module load StdEnv/2023 python/3.11; set -u
    E=$SCRATCH/hf_env; [ -x $E/bin/hf ] || { virtualenv -q --no-download $E; $E/bin/pip install -q --no-index huggingface_hub==0.36.2; }
    export HF_HOME=$SCRATCH/cache/hf; mkdir -p $HF_HOME $D
    $E/bin/hf auth whoami >/dev/null 2>&1 || $E/bin/hf auth login
    $E/bin/hf download mistralai/Mistral-Nemo-Base-2407 --revision a4477a2f977929a969745b69bbd62e03043551a5 --exclude 'consolidated*' --local-dir $D
  fi; echo "model in place: $D"
fi
echo "next:  cd $SCRATCH/$P && STAGE=TEST bash submit.sh     (dry run)"
