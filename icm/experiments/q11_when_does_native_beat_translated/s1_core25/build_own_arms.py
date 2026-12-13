"""Stage 1, step 2 (CPU): the training arms built from the model's own chains, core 24 + en, with the q09
rules and seeds (functions imported unchanged from q09):

  own_unlabelled   one own chain, picked at random, no label
  gold_filtered    one own chain whose answer equals the gold answer (upper bound on correctness)

Chains are picked from the FULL pool (every usable chain). Every arm covers every (language, problem) pool for
which it has a usable completion (a chain with a '#### N' line); coverage per arm and language is printed and
written to results/arms_core24_coverage.json. The translated arm covers every pair.

Pools: the core-25 files of the Qwen 67-language record (POOLS_CORE25 overrides the folder; the original run read
a snapshot of the same files, chain for chain identical).

    python -m icm.experiments.q11_when_does_native_beat_translated.s1_core25.build_own_arms
"""
import argparse
import json
import os
from collections import Counter, defaultdict

from ....method import data
from ...q09_does_the_dataset_beat_translation.build_gold_arm import gold_chain
from ..common import CORE_RESULTS, RECORD_QWEN66, RUNS_CORE24, completion_of, core25, language_selection, own_chain, prompt_of

POOLS = os.environ.get("POOLS_CORE25", str(RECORD_QWEN66))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["own_unlabelled", "gold_filtered"], choices=["own_unlabelled", "gold_filtered"])
    a = ap.parse_args()
    langs = set(core25(language_selection()))
    assert len(langs) == 25, len(langs)
    full = data.load_pools(POOLS, langs)
    assert {p["lang"] for p in full.values()} == langs

    cov_path = CORE_RESULTS / "arms_core24_coverage.json"
    coverage = json.load(open(cov_path)) if cov_path.exists() else {}
    for arm in a.arms:
        st = defaultdict(Counter)
        with open(RUNS_CORE24 / f"sft_{arm}.jsonl", "w", encoding="utf-8") as h:
            for iid in sorted(full):
                p = full[iid]
                st[p["lang"]]["pools"] += 1
                if arm == "own_unlabelled":
                    c = own_chain(iid, p["chains"])
                else:
                    c = gold_chain(iid, p["chains"], p["gold"])
                if c is None:
                    st[p["lang"]]["no_usable_chain"] += 1
                    continue
                h.write(json.dumps({"id": iid, "lang": p["lang"], "prompt": prompt_of(p["question"]),
                                    "completion": completion_of(c["text"])}, ensure_ascii=False) + "\n")
                st[p["lang"]]["kept"] += 1
                st[p["lang"]]["correct"] += data.match(c["answer"], p["gold"])   # audit only, after selection
        tot = sum((v for v in st.values()), Counter())
        coverage[arm] = {l: dict(v) for l, v in sorted(st.items())}
        print(f"{arm}: {tot['kept']}/{tot['pools']} pools kept ({tot['kept']/tot['pools']:.4f}); "
              f"abstained {tot['abstained']}, no usable chain {tot['no_usable_chain']}; "
              f"training chains correct (audit) {tot['correct']/max(1, tot['kept']):.4f}", flush=True)
        low = sorted((v["kept"] / v["pools"], l) for l, v in st.items())[:5]
        print("   lowest coverage:", ", ".join(f"{l} {r:.3f}" for r, l in low))
    json.dump(coverage, open(cov_path, "w"), indent=1)


if __name__ == "__main__":
    main()
