"""Stage 1 (CPU job): the label-free per-language statistics of the Qwen records.

  A      cross-lingual agreement: share of problems where the language's plurality answer (over usable chains:
         parsed, non-empty, not truncated) matches the majority of the other languages' pluralities in the same
         record (match with 0.5% tolerance; no gold)
  S      self-consistency: mean within-pool plurality share
  plur_acc  plurality accuracy against gold (reference only; not used by any rule)
Records: full66 (67 languages, jury = the other 66) and full37 (37 languages, jury = the other 36). For full66
also A with the jury restricted to the core 25. Read-only on the records. -> hypotheses/agreement.json

    python -m icm.experiments.q11_when_does_native_beat_translated.s1_core25.agreement
"""
import json

from ..common import (CORE_RESULTS, HYP, RECORD_QWEN37, RECORD_QWEN66, agreement, core25, language_selection,
                      plurality_accuracy, record_statistics, self_consistency)

RECORDS = {"full66": RECORD_QWEN66, "full37": RECORD_QWEN37}


def main():
    c25 = core25(language_selection())
    result = {}
    for name, root in RECORDS.items():
        plur, gold = record_statistics(root)
        langs = sorted(plur)
        A = agreement(plur, langs, langs)
        A25 = agreement(plur, [l for l in langs if l in c25], c25) if name == "full66" else {}
        result[name] = {}
        for L in langs:
            result[name][L] = {"A": A[L], "S": self_consistency(plur[L]), "plur_acc": plurality_accuracy(plur[L], gold[L]),
                               "n_pools": len(plur[L])}
            if L in A25:
                result[name][L]["A_core25_jury"] = A25[L]
        print(name, "done", flush=True)
    HYP.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(HYP / "agreement.json", "w"), indent=1)
    # check against an earlier 25-jury estimate, where that file exists
    est_path = CORE_RESULTS / "existing_data_analyses.json"
    if est_path.exists():
        est = json.load(open(est_path))["D_agreement_bias"]["per_language"]
        diffs = [abs(result["full66"][l]["A_core25_jury"] - est[l]["estimated"]) for l in est if l in result["full66"]]
        print(f"check vs D_agreement_bias.estimated: max |diff| = {max(diffs):.4f} over {len(diffs)} languages")


if __name__ == "__main__":
    main()
