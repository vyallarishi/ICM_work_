#!/usr/bin/env bash
# Run on a Narval LOGIN node:  bash job_transfer2/setup.sh     Adds the missing models and data to $SCRATCH, downloads Gemma from Hugging Face
# (gated: the account must have accepted the licence at huggingface.co/google/gemma-3-12b-pt) and rebuilds our text-only copy.
# Never overwrites an existing file; submits nothing; can be run again after an interruption.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); : "${SCRATCH:?}"; U=$SCRATCH/to_narval_files; M=$SCRATCH/multilingual-icm/assets/models; N=gemma-3-12b-pt-text
(cd $H && sha256sum -c --quiet PARTS.sha256) && echo "1/4 download complete"
mkdir -p $U $M; cat $H/models.tar.part* | tar -C $U -xf -; cat $H/data.tar.zst.part* | zstd -dc --long=27 | tar -C $U -xf -
(cd $U && sha256sum -c --quiet $H/FILES.sha256) && echo "2/4 files unpacked"
while read -r s f; do f=${f#\*}; mkdir -p "$(dirname "$SCRATCH/$f")"; [ -e "$SCRATCH/$f" ] || ln "$U/$f" "$SCRATCH/$f"; done < $H/FILES.sha256
(cd $SCRATCH && sha256sum -c --quiet $H/FILES.sha256) && echo "3/4 files in place"
if [ ! -e $M/$N ]; then
  set +u; module load StdEnv/2023 python/3.11; set -u
  E=$SCRATCH/hf_env; [ -x $E/bin/hf ] || { virtualenv -q --no-download $E; $E/bin/pip install -q --no-index huggingface_hub==0.36.2; }
  export HF_HOME=$SCRATCH/cache/hf; mkdir -p $HF_HOME; unset HF_HUB_OFFLINE || true
  $E/bin/hf auth whoami >/dev/null 2>&1 || $E/bin/hf auth login
  $E/bin/hf download google/gemma-3-12b-pt --revision 295efb63d01a7017928f273a94ebb86105c9526f --local-dir $M/gemma-3-12b-pt
  nice python3 $H/make_gemma_text.py $M/gemma-3-12b-pt $M/$N
fi
if (cd $M/$N && nice sha256sum -c --quiet $H/$N.sha256); then echo "4/4 Gemma identical to Rorqual's"; else echo "GEMMA FILES DIFFER: do not submit, tell Claude"; exit 1; fi
[ -e $SCRATCH/narval_nllb/jobs/$N.sha256 ] || cp $H/$N.sha256 $SCRATCH/narval_nllb/jobs/
echo "ALL OK. Next: dry runs in $SCRATCH/narval_nllb"
