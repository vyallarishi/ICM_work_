"""Stage 2, step 1 (CPU): the 38-language training sets and test set (core 25 + 13 extension languages chosen by
the frozen rule: 5 below the agreement floor, 8 in the band just above it).

Inputs (read-only): runs_core24/sft_translated.jsonl, runs_core24/sft_own_unlabelled.jsonl,
runs_all67/sft_translated.jsonl, runs_core24/eval_pipeline.jsonl, runs_core24/eval_heldout.jsonl (stage 1), the
Qwen 67-language record (own chains of the 13 extension languages), hypotheses/agreement.json (A).
Outputs (floor/runs/): sft_translated.jsonl, sft_own_unlabelled.jsonl, sft_routed.jsonl, eval_floor.jsonl,
coverage.json.

  translated       the dataset's translated gold solution
  own_unlabelled   one random own chain (core rows: the stage-1 file unchanged; extension rows: own_chain, same seed rule)
  routed           per language: own_unlabelled if A(L) >= tau, else translated. No gold anywhere in the routing.

    python -m icm.experiments.q11_when_does_native_beat_translated.s2_floor38.build_sets
"""
import json
from collections import Counter, defaultdict

from ....method import data
from ..common import (BAND, BELOW, FLOOR, HYP, RECORD_QWEN66, RUNS_ALL67, RUNS_CORE24, TAU, completion_of, core25,
                      language_selection, own_chain, prompt_of, rows)

OUT = FLOOR / "runs"
RECORD = str(RECORD_QWEN66)
EXT = BELOW + BAND


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A = {l: v["A"] for l, v in json.load(open(HYP / "agreement.json"))["full66"].items()}
    core = core25(language_selection())
    langs = core + EXT
    assert len(set(langs)) == 38 and all(A[l] < TAU for l in BELOW) and all(TAU <= A[l] < 0.90 for l in BAND), "language groups vs agreement.json"
    route = {l: ("own_unlabelled" if A[l] >= TAU else "translated") for l in langs}
    assert sorted(l for l in langs if route[l] == "translated") == sorted(["sw", "eu"] + BELOW)

    # translated: core rows as they are, extension rows from the all-67 file (same builder format)
    trans = {r["id"]: r for r in rows(RUNS_CORE24 / "sft_translated.jsonl")}
    for r in rows(RUNS_ALL67 / "sft_translated.jsonl", set(EXT)):
        assert r["prompt"].startswith("Question: ") and r["prompt"].endswith("\nAnswer:") and r["completion"].rstrip().endswith(r["completion"].split("####")[-1].rstrip())
        trans[r["id"]] = r
    # own: core rows as they are, extension rows built from the record
    own = {r["id"]: r for r in rows(RUNS_CORE24 / "sft_own_unlabelled.jsonl")}
    cov = defaultdict(Counter)
    pools = data.load_pools(RECORD, set(EXT))
    for iid in sorted(pools):
        p = pools[iid]
        cov[p["lang"]]["pools"] += 1
        c = own_chain(iid, p["chains"])
        if c is None:
            cov[p["lang"]]["no_usable_chain"] += 1
            continue
        own[iid] = {"id": iid, "lang": p["lang"], "prompt": prompt_of(p["question"]), "completion": completion_of(c["text"])}
        cov[p["lang"]]["kept"] += 1
        cov[p["lang"]]["correct"] += data.match(c["answer"], p["gold"])   # audit only
    del pools
    for l in EXT:
        print(f"own {l}: kept {cov[l]['kept']}/{cov[l]['pools']}, correct {cov[l]['correct'] / max(1, cov[l]['kept']):.3f}", flush=True)

    def write(name, pick):
        n = Counter()
        with open(OUT / f"sft_{name}.jsonl", "w", encoding="utf-8") as h:
            for iid in sorted(set(trans) | set(own)):
                lang = iid.split("_")[1]
                if lang not in route:
                    continue
                r = pick(iid, lang)
                if r is None:
                    continue
                h.write(json.dumps(r, ensure_ascii=False) + "\n"); n[lang] += 1
        print(f"sft_{name}: {sum(n.values())} rows, {len(n)} languages", flush=True)
        return dict(n)

    counts = {"translated": write("translated", lambda i, l: trans.get(i)),
              "own_unlabelled": write("own_unlabelled", lambda i, l: own.get(i)),
              "routed": write("routed", lambda i, l: (own if route[l] == "own_unlabelled" else trans).get(i))}

    # evaluation set: core test rows + the 13 extension languages' rows from the held-out file
    n = Counter()
    with open(OUT / "eval_floor.jsonl", "w", encoding="utf-8") as h:
        for src, keep in ((RUNS_CORE24 / "eval_pipeline.jsonl", set(core)), (RUNS_CORE24 / "eval_heldout.jsonl", set(EXT))):
            for r in rows(src, keep):
                r["group"] = "core" if r["lang"] in core else ("below" if r["lang"] in BELOW else "band")
                h.write(json.dumps(r, ensure_ascii=False) + "\n"); n[r["lang"]] += 1
    assert set(n) == set(langs), set(langs) - set(n)
    print("eval_floor:", sum(n.values()), "rows;", dict(n), flush=True)
    json.dump({"tau": TAU, "route": route, "A": {l: A[l] for l in langs}, "train_counts": counts,
               "extension_own_coverage": {l: dict(cov[l]) for l in EXT}, "eval_counts": dict(n)},
              open(OUT / "coverage.json", "w"), indent=1)


if __name__ == "__main__":
    main()
