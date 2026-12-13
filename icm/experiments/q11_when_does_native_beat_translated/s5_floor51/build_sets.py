"""Stage 5, step 1 (CPU): the 51-language (50 + English) training sets and test set: the 38 languages of stage 2
plus 13 new ones (pt it nl pl cs | ar fa he hi el | ta ne ur), all predicted native by the frozen rule.

Inputs (read-only): floor/runs/{sft_translated,sft_own_unlabelled,eval_floor}.jsonl and coverage.json (stage 2),
runs_all67/sft_translated.jsonl and runs_core24/eval_heldout.jsonl (the 13 new languages), the Qwen 67-language
record, hypotheses/agreement.json (A, S), s4_controls/inputs/floor_inputs.json (S thresholds).
Outputs (<floor50>/runs/): sft_translated, sft_own_unlabelled, sft_routed, sft_random_mix, sft_union,
sft_s_routed_<student> (x3), sft_longest (the 2,000 longest rows of translated + own, for the memory smoke test),
eval_floor50.jsonl, coverage50.json (routes, counts, per-language chain statistics, sha256 of every file).

  translated       the dataset's translated gold solution (38-set rows unchanged; new rows from the all-67 file)
  own_unlabelled   one own chain per problem, for all 51 languages from the record, picked with the label-free chain
                   check (common.checked_own_chain): the chain must end in '#### <its own parsed answer>' and be
                   written in the language. The seeded pick of the earlier stages is kept wherever it passes;
                   otherwise a passing chain is drawn with the same seeded rule; a problem with no passing chain has
                   no own row. No gold is used.
  routed           A-rule: own if A >= tau else translated
  random_mix       per example: translated with probability (translated-routed languages / 51), else own
  union            translated AND own for every pool (2x)
  s_routed_<student>   S-rule at the student's frozen threshold

--original builds own_unlabelled as the first run of this stage did, without the chain check: the 38-set rows are
the stage-2 file unchanged and the 13 new languages are picked with common.own_chain. It does not write sft_longest.

    python -m icm.experiments.q11_when_does_native_beat_translated.s5_floor51.build_sets [--original]
"""
import argparse
import json
import random
from collections import Counter, defaultdict

from ....method import data
from ..common import (FLOOR, FLOOR50, FLOOR_INPUTS, HYP, NEW, RECORD_QWEN66, RUNS_ALL67, RUNS_CORE24, TAU, checked_own_chain,
                      completion_of, own_chain, prompt_of, rows, sha)

OUT = FLOOR50 / "runs"
RECORD = str(RECORD_QWEN66)
S_THR = json.load(open(FLOOR_INPUTS))["s_thresholds"]
assert S_THR == {"Qwen3-14B-Base": 0.847, "Mistral-Nemo-Base-2407": 0.718, "gemma-3-12b-pt-text": 0.718}, S_THR


def unchecked_own():
    """own rows as in the first run: the 38-set rows unchanged + the 13 new languages from the record, same
    chain-selection rule, no chain check."""
    own = {r["id"]: r for r in rows(FLOOR / "runs/sft_own_unlabelled.jsonl")}
    cov = defaultdict(Counter)
    pools = data.load_pools(RECORD, set(NEW))
    for iid in sorted(pools):
        p = pools[iid]
        cov[p["lang"]]["pools"] += 1
        c = own_chain(iid, p["chains"])
        if c is None:
            cov[p["lang"]]["no_usable_chain"] += 1
            continue
        own[iid] = {"id": iid, "lang": p["lang"], "prompt": prompt_of(p["question"]), "completion": completion_of(c["text"])}
        cov[p["lang"]]["kept"] += 1
        cov[p["lang"]]["correct"] += data.match(c["answer"], p["gold"])   # audit only, never used for selection
    del pools
    for l in NEW:
        print(f"own {l}: kept {cov[l]['kept']}/{cov[l]['pools']}, correct {cov[l]['correct'] / max(1, cov[l]['kept']):.3f}", flush=True)
    assert all(cov[l]["kept"] >= 7400 for l in NEW), {l: dict(cov[l]) for l in NEW}
    return own, cov


def checked_own(langs, langs38):
    """own rows for every language from the record, with the chain check."""
    stage2 = {r["id"]: r["completion"] for r in rows(FLOOR / "runs/sft_own_unlabelled.jsonl")}
    own, cov = {}, defaultdict(Counter)
    for lang in langs:                                   # one language at a time keeps memory low
        pools = data.load_pools(RECORD, {lang})
        for iid in sorted(pools):
            p = pools[iid]; cov[lang]["pools"] += 1
            c, how = checked_own_chain(iid, lang, p["chains"])
            cov[lang][how] += 1
            if c is None:
                continue
            comp = completion_of(c["text"])
            if how == "same":
                cov[lang]["same_as_stage2_file"] += stage2.get(iid) == comp
            own[iid] = {"id": iid, "lang": lang, "prompt": prompt_of(p["question"]), "completion": comp}
            cov[lang]["kept"] += 1; cov[lang]["correct"] += data.match(c["answer"], p["gold"])   # audit only
        v = cov[lang]
        print(f"own {lang}: kept {v['kept']}/{v['pools']} (same {v['same']}, redrawn {v['redrawn']}, none {v['none']}); "
              f"correct {v['correct'] / max(1, v['kept']):.3f}", flush=True)
        # a kept pick must be the row stage 2 wrote for that problem (the 13 new languages have no stage-2 row)
        assert lang not in langs38 or v["same_as_stage2_file"] >= 0.995 * v["same"], \
            f"{lang}: the seeded pick does not reproduce the stage-2 file ({v['same_as_stage2_file']}/{v['same']})"
        assert v["kept"] >= 0.90 * v["pools"], f"{lang}: fewer than 90% of problems keep an own row"
        del pools
    return own, cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", action="store_true", help="own_unlabelled without the chain check, as in the first run")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "coverage50.json").exists():   # never rebuild over files made with the other rule: adapters are named after them
        was = bool(json.load(open(OUT / "coverage50.json")).get("chain_check"))
        assert was == (not a.original), f"{OUT} holds training files built {'with' if was else 'without'} the chain check"
    ag = json.load(open(HYP / "agreement.json"))["full66"]
    A = {l: v["A"] for l, v in ag.items()}; S = {l: v["S"] for l, v in ag.items()}
    cov38 = json.load(open(FLOOR / "runs/coverage.json"))
    langs38 = sorted(cov38["route"]); assert len(langs38) == 38 and cov38["tau"] == TAU
    assert not set(NEW) & set(langs38) and all(A[l] >= 0.90 for l in NEW), "the 13 new languages must be unused and A >= 0.90"
    langs = langs38 + NEW; assert len(set(langs)) == 51
    route = {l: ("own_unlabelled" if A[l] >= TAU else "translated") for l in langs}
    rerouted = sorted(l for l in langs if route[l] == "translated")
    assert rerouted == sorted(["am", "sw", "mn", "cy", "km", "eu", "ky"]), rerouted
    assert all(route[l] == cov38["route"][l] for l in langs38), "A-route of the 38 must be unchanged"
    s_route = {st: {l: ("own_unlabelled" if S[l] >= thr else "translated") for l in langs} for st, thr in S_THR.items()}
    p_mix = len(rerouted) / len(langs)

    # translated: the 38-set rows unchanged + the 13 new languages from the all-67 file
    trans = {r["id"]: r for r in rows(FLOOR / "runs/sft_translated.jsonl")}
    for r in rows(RUNS_ALL67 / "sft_translated.jsonl", set(NEW)):
        assert r["prompt"].startswith("Question: ") and r["prompt"].endswith("\nAnswer:") and "####" in r["completion"], r["id"]
        trans[r["id"]] = r
    own, cov = unchecked_own() if a.original else checked_own(langs, langs38)
    for i, r in own.items():
        assert a.original or i not in trans or trans[i]["prompt"] == r["prompt"], i

    ids = sorted(i for i in set(trans) | set(own) if i.split("_")[1] in route)
    lang = lambda i: i.split("_")[1]

    def write(name, pick, double=False):
        n = Counter()
        with open(OUT / f"sft_{name}.jsonl", "w", encoding="utf-8") as h:
            for i in ids:
                for r in (pick(i) if double else [pick(i)]):
                    if r is not None:
                        h.write(json.dumps(r, ensure_ascii=False) + "\n"); n[lang(i)] += 1
        print(f"sft_{name}: {sum(n.values())} rows, {len(n)} languages", flush=True)
        return dict(n)

    by_route = lambda rt: (lambda i: (own if rt[lang(i)] == "own_unlabelled" else trans).get(i))
    counts = {"translated": write("translated", lambda i: trans.get(i)),
              "own_unlabelled": write("own_unlabelled", lambda i: own.get(i)),
              "routed": write("routed", by_route(route)),
              "random_mix": write("random_mix", lambda i: (trans if random.Random(f"mix-{i}").random() < p_mix else own).get(i) or trans.get(i) or own.get(i)),
              "union": write("union", lambda i: [trans.get(i), own.get(i)], double=True)}
    for st, rt in s_route.items():
        counts[f"s_routed_{st}"] = write(f"s_routed_{st}", by_route(rt))
    if not a.original:   # the longest rows, to check memory at the larger token limit before the trainings
        longest = sorted([trans[i] for i in sorted(trans)] + list(own.values()), key=lambda r: -(len(r["prompt"]) + len(r["completion"])))[:2000]
        with open(OUT / "sft_longest.jsonl", "w", encoding="utf-8") as h:
            for r in longest:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("sft_longest: 2000 rows;", dict(Counter(r["lang"] for r in longest).most_common(8)), flush=True)

    # evaluation set: the 38-set rows (with their groups) + the 13 new languages' held-out rows (group "new")
    n = Counter()
    with open(OUT / "eval_floor50.jsonl", "w", encoding="utf-8") as h:
        for r in rows(FLOOR / "runs/eval_floor.jsonl"):
            h.write(json.dumps(r, ensure_ascii=False) + "\n"); n[r["lang"]] += 1
        for r in rows(RUNS_CORE24 / "eval_heldout.jsonl", set(NEW)):
            r["group"] = "new"
            h.write(json.dumps(r, ensure_ascii=False) + "\n"); n[r["lang"]] += 1
    assert set(n) == set(langs) and all(1316 <= v <= 1317 for v in n.values()), dict(n)
    print("eval_floor50:", sum(n.values()), "rows;", dict(n), flush=True)

    files = sorted(OUT.glob("*.jsonl"))
    out = {"tau": TAU, "languages": langs, "new": NEW, "route": route, "rerouted": rerouted, "s_thresholds": S_THR,
           "s_route": s_route, "s_rerouted": {st: sorted(l for l in langs if rt[l] == "translated") for st, rt in s_route.items()},
           "random_mix_translated_share": p_mix, "A": {l: A[l] for l in langs}, "S": {l: S[l] for l in langs},
           "train_counts": counts, "new_own_coverage": {l: dict(cov[l]) for l in NEW}, "eval_counts": dict(n),
           "sha256": {f.name: sha(f) for f in files}}
    if not a.original:
        out.update({"chain_check": True, "record": RECORD, "own": {l: dict(cov[l]) for l in langs}})
        tot = Counter()
        for l in langs:
            tot.update(cov[l])
        print("ALL:", dict(tot), flush=True)
    json.dump(out, open(OUT / "coverage50.json", "w"), indent=1)
    for f in files:
        print(f"{sha(f)}  {f.name}")


if __name__ == "__main__":
    main()
