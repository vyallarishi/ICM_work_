#!/usr/bin/env bash
# Run on a Narval LOGIN node. Packs the finished new adapters (Mistral second seed; Qwen cleaned rerun) and pushes them to a new branch of the
# public repo with the results deploy key, so that they can be scored on Rorqual. It only reads the adapters: nothing is deleted, submitted or cancelled.
set -euo pipefail
REPO=${REPO:-git@github.com:vyallarishi/ICM_work_.git}; KEY=${KEY:-$HOME/.ssh/github_transfer}; A=$SCRATCH/fir_nllb/adapters
BR=adapters-$(date +%m%d-%H%M%S); W=$SCRATCH/adapters_transfer/$BR; M=Mistral-Nemo-Base-2407; Q=Qwen3-14B-Base
[ -f $KEY ] || { echo "no key at $KEY: tell Claude"; exit 1; }
export GIT_SSH_COMMAND="ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
g() { git -C $W -c user.name=transfer -c user.email=transfer@localhost "$@"; }
mkdir -p $W; git -C $W init -q; g checkout -q --orphan $BR; g remote add origin $REPO; n=0
for s in "mistral_s2 $M/own_m_s2 $M/nllb_own_m_s2 $M/translated_m_s2 $M/nllb_gold_m_s2" "qwen_v2 $Q/own_unlabelled_v2_s1 $Q/routed_v2_s1"; do
  set -- $s; name=$1; shift; ok=1; files=""
  for d in "$@"; do if [ -s $A/$d/adapter_model.safetensors ] && [ -f $A/$d/q09_train_args.json ]; then files="$files $d/adapter_model.safetensors $d/adapter_config.json $d/q09_train_args.json"; else echo "NOT FINISHED: $d"; ok=0; fi; done
  if [ $ok != 1 ]; then echo "skipping $name"; continue; fi
  (cd $A && sha256sum $files) > $W/$name.sha256
  tar -C $A -cf - $files | split -b 95M -d - $W/$name.tar.part; (cd $W && sha256sum $name.tar.part* > $name.parts.sha256)
  g add -A; g commit -q -m "$name adapters from Narval"; g push -q -u origin $BR; echo "PUSHED $name: $(ls $W/$name.tar.part* | wc -l) parts"; n=$((n + 1))
done
echo "DONE: $n of 2 sets pushed to branch $BR"
