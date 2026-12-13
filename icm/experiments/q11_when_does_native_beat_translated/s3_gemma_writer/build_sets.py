"""Stage 3, step 1 (CPU): the training arms written by a second model, Gemma-3-12B, on the core 25 languages.
Reads the Gemma record, runs_core24/sft_translated.jsonl and gemma/agreement_gemma.json (agreement.py).
Writes gemma/runs/sft_gemma_own_unlabelled.jsonl, sft_gemma_gold_filtered.jsonl, sft_gemma_routed.jsonl, coverage.json.

  gemma_own_unlabelled   one random usable Gemma chain (own_chain, same seed rule)
  gemma_routed           Gemma chain where A_gemma >= tau (the stage-1 tau, not refitted), translated solution below
  gemma_gold_filtered    one random Gemma chain whose answer equals gold (upper bound on correctness)

    python -m icm.experiments.q11_when_does_native_beat_translated.s3_gemma_writer.build_sets
"""
import json
from collections import Counter, defaultdict

from ....method import data
from ...q09_does_the_dataset_beat_translation.build_gold_arm import gold_chain
from ..common import GEMMA as G
from ..common import RECORD_GEMMA25, RUNS_CORE24, TAU, completion_of, core25, language_selection, own_chain, prompt_of

ROOT = str(RECORD_GEMMA25)
OUT = G / "runs"
OUT.mkdir(parents=True, exist_ok=True)

A = {l: v["A"] for l, v in json.load(open(G / "agreement_gemma.json")).items()}
core = core25(language_selection())
assert set(A) == set(core), set(A) ^ set(core)
route = {l: ("gemma" if A[l] >= TAU else "translated") for l in core}
trans = {}
for line in open(RUNS_CORE24 / "sft_translated.jsonl", encoding="utf-8"):
    r = json.loads(line); trans[r["id"]] = r
pools = data.load_pools(ROOT, set(core))
print(f"gemma pools loaded: {len(pools)}", flush=True)
own, gold, cov = {}, {}, defaultdict(Counter)
for iid in sorted(pools):
    p = pools[iid]; L = p["lang"]; cov[L]["pools"] += 1
    c = own_chain(iid, p["chains"])
    if c is not None:
        own[iid] = {"id": iid, "lang": L, "prompt": prompt_of(p["question"]), "completion": completion_of(c["text"])}
        cov[L]["own_kept"] += 1; cov[L]["own_correct"] += data.match(c["answer"], p["gold"])
    g = gold_chain(iid, p["chains"], p["gold"])
    if g is not None:
        gold[iid] = {"id": iid, "lang": L, "prompt": prompt_of(p["question"]), "completion": completion_of(g["text"])}
        cov[L]["gold_kept"] += 1
del pools


def write(name, pick):
    n = Counter()
    with open(OUT / f"sft_{name}.jsonl", "w", encoding="utf-8") as h:
        for iid in sorted(set(trans) | set(own)):
            L = iid.split("_")[1]
            if L not in route:
                continue
            r = pick(iid, L)
            if r is not None:
                h.write(json.dumps(r, ensure_ascii=False) + "\n"); n[L] += 1
    print(f"sft_{name}: {sum(n.values())} rows", flush=True)
    return dict(n)


counts = {"gemma_own_unlabelled": write("gemma_own_unlabelled", lambda i, l: own.get(i)),
          "gemma_gold_filtered": write("gemma_gold_filtered", lambda i, l: gold.get(i)),
          "gemma_routed": write("gemma_routed", lambda i, l: (own if route[l] == "gemma" else trans).get(i))}
for L in core:
    print(f"{L}: A={A[L]:.3f} route={route[L]:10s} own kept {cov[L]['own_kept']}/{cov[L]['pools']} "
          f"correct {cov[L]['own_correct'] / max(1, cov[L]['own_kept']):.3f} gold kept {cov[L]['gold_kept']}", flush=True)
split = Counter(route.values())
print("split:", dict(split), "| below tau:", sorted(l for l in core if route[l] == "translated"), flush=True)
json.dump({"tau": TAU, "A_gemma": A, "route": route, "split": dict(split), "train_counts": counts,
           "coverage": {l: dict(cov[l]) for l in core}}, open(OUT / "coverage.json", "w"), indent=1)
