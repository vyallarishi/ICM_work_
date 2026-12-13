"""Stage 5 (CPU): sft_oracle_<student>.jsonl for the 51-language set, from this stage's main evaluation: per
language the arm (own_unlabelled or translated) with the higher test accuracy in
results/floor50_<student>_main_s1.json. A test-set oracle by construction (bar R1c): the per-language argmax of
the two pure arms, not an upper bound. Writes runs/sft_oracle_<student>.jsonl and runs/oracle_<student>_route.json.

    python -m icm.experiments.q11_when_does_native_beat_translated.s5_floor51.build_oracle <student>
"""
import json
import sys
from collections import Counter

from ..common import FLOOR50 as N

st = sys.argv[1]
RUNS = N / "runs"
res = json.load(open(N / f"results/floor50_{st}_main_s1.json"))["arms"]
T, O = res["translated_s1"]["accuracy"], res["own_unlabelled_s1"]["accuracy"]
langs = json.load(open(RUNS / "coverage50.json"))["languages"]
route = {l: ("own_unlabelled" if O[l] >= T[l] else "translated") for l in langs}
print("oracle picks translated in:", sorted(l for l in langs if route[l] == "translated"), flush=True)


def load(name):
    d = {}
    for line in open(RUNS / f"sft_{name}.jsonl", encoding="utf-8"):
        r = json.loads(line); d[r["id"]] = r
    return d


trans, own = load("translated"), load("own_unlabelled")
n = Counter()
with open(RUNS / f"sft_oracle_{st}.jsonl", "w", encoding="utf-8") as h:
    for i in sorted(set(trans) | set(own)):
        lang = i.split("_")[1]
        r = (own if route[lang] == "own_unlabelled" else trans).get(i)
        if r is not None:
            h.write(json.dumps(r, ensure_ascii=False) + "\n"); n[lang] += 1
print(f"sft_oracle_{st}: {sum(n.values())} rows, {len(n)} languages", flush=True)
json.dump({"student": st, "route": route, "own_minus_translated": {l: round(100 * (O[l] - T[l]), 2) for l in langs}, "counts": dict(n)},
          open(RUNS / f"oracle_{st}_route.json", "w"), indent=1)
