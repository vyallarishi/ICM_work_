"""Stage 3 (CPU job): label-free agreement A and self-consistency S per language on the Gemma-3-12B record
(jury = the other 24 Gemma languages), same definitions and functions as stage 1. -> gemma/agreement_gemma.json

    python -m icm.experiments.q11_when_does_native_beat_translated.s3_gemma_writer.agreement
"""
import json

from ..common import GEMMA, RECORD_GEMMA25, agreement, plurality_accuracy, record_statistics, self_consistency

plur, gold = record_statistics(RECORD_GEMMA25)
langs = sorted(plur)
A = agreement(plur, langs, langs)
res = {L: {"A": A[L], "S": self_consistency(plur[L]), "plur_acc": plurality_accuracy(plur[L], gold[L]),
           "n_pools": len(plur[L])} for L in langs}
GEMMA.mkdir(parents=True, exist_ok=True)
json.dump(res, open(GEMMA / "agreement_gemma.json", "w"), indent=1)
print("done", len(res), "languages")
