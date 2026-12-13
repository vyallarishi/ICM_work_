"""One streaming pass over the two generation records -> chain_correctness.json (small per-language cache).
Usable chain = non-empty text, finish_reason != 'length', and a parsed answer (pred_number not None): the
definition used by icm.method.data.load_pools and s1_core25/agreement.py. Per language:
  corr_pool    mean over pools (with >= 1 usable chain) of the share of usable chains with candidates[].correct
               -> the expected correctness of 'one random usable chain per pool', i.e. of the native training arm.
               THIS is the 'chain correctness' signal used in the analyses.
  corr_chain   correct usable chains / usable chains (chain-weighted)
  corr_all     correct candidates / all candidates (unusable chains count as wrong)
  usable_share usable chains / all candidates
Read-only on the records. CPU job (it reads both records in full).

    python -m icm.experiments.q11_when_does_native_beat_translated.s6_rule_analysis.chain_correctness
"""
import json, time

from ..common import RECORD_GEMMA25, RECORD_QWEN66, RULES, out_dir

RECORDS = {"qwen": RECORD_QWEN66 / "final/pooled/generated",
           "gemma": RECORD_GEMMA25 / "final/pooled/generated"}
OUT = out_dir(RULES) / "chain_correctness.json"
res = {}
for name, root in RECORDS.items():
    res[name] = {"_source": str(root)}
    for path in sorted(root.glob("*.jsonl")):
        t = time.time(); pools = cands = usable = corr_all = corr_us = pools_us = 0; share_sum = 0.0
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line); pools += 1; u = k = 0
                for c in r.get("candidates", []):
                    cands += 1; ok = bool(c.get("correct")); corr_all += ok
                    if (c.get("text") or "").strip() and c.get("finish_reason") != "length" and c.get("pred_number") is not None:
                        u += 1; k += ok
                usable += u; corr_us += k
                if u:
                    pools_us += 1; share_sum += k / u
        res[name][path.stem] = {"pools": pools, "pools_with_usable": pools_us, "candidates": cands, "usable": usable,
                                "correct_all": corr_all, "correct_usable": corr_us,
                                "corr_pool": share_sum / pools_us, "corr_chain": corr_us / usable,
                                "corr_all": corr_all / cands, "usable_share": usable / cands,
                                "usable_per_pool": usable / pools}
        print(name, path.stem, pools, f"{res[name][path.stem]['corr_pool']:.4f}", f"{time.time()-t:.1f}s", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
