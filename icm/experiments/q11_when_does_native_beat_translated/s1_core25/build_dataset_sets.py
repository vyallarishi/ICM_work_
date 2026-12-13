"""Stage 1, step 1 (CPU): the `translated` training arm and the test sets, built from the dataset only.

  --layer core24   runs_core24/sft_translated.jsonl   the FULL train split (7,473 problems) x (core 24 + en);
                                     completion = the dataset's translated gold solution up to its '#### N' line (q09 rules)
                   runs_core24/eval_pipeline.jsonl    the FULL test split (1,319 problems, minus ids 0 and 5, the
                                     generation prompt's demonstrations) x (core 24 + en)
                   runs_core24/eval_heldout.jsonl     the same x the 42 extension languages NOT in the core
                                     (never trained on in this stage; stages 2 and 5 take their new languages' rows here);
                                     one broken Khmer row is left out, so km has 1,316 rows
                   runs_core24/eval_mgsm_human.jsonl  MGSM human translations (results/mgsm_eval_human.jsonl), tiers
                                     re-labelled to this language selection
  --layer all67    runs_all67/sft_translated.jsonl    the same translated arm for every language (66 + en); stages 2 and 5
                                     take the translated rows of their new languages here

Rows use the q09 formats, so q09 train_lora.py / evaluate.py run unchanged. English gets tier "ref" (the source
language, outside every tier).

    python -m icm.experiments.q11_when_does_native_beat_translated.s1_core25.build_dataset_sets --layer core24
"""
import argparse
import json
from collections import Counter

from ..common import CORE_RESULTS, DATASET, RUNS_ALL67, RUNS_CORE24, completion_of, language_selection, prompt_of

N_TRAIN, N_TEST = 7473, 1319
FEW_SHOT_TEST_IDS = {0, 5}   # the generation prompt's 2-shot demonstrations: excluded from every eval set
BROKEN_TEST_ROWS = {"test_km_382"}   # a broken Khmer translation (13,183 characters) on which the evaluation fails


def translated_arm(langs, path):
    """One row per (language, problem) with a usable translated solution; languages in the given order."""
    from datasets import load_from_disk
    st = Counter()
    with open(path, "w", encoding="utf-8") as h:
        for lang in langs:
            rows = {int(r["id"].rsplit("_", 1)[1]): r for r in load_from_disk(f"{DATASET}/train/{lang}")}
            assert len(rows) == N_TRAIN and set(rows) == set(range(N_TRAIN)), (lang, len(rows))
            for i in range(N_TRAIN):
                comp = completion_of(rows[i]["answer"])
                if comp is None:
                    st[f"{lang}:no_usable_translation"] += 1
                    continue
                h.write(json.dumps({"id": rows[i]["id"], "lang": lang, "prompt": prompt_of(rows[i]["question"]),
                                    "completion": comp}, ensure_ascii=False) + "\n")
                st[lang] += 1
    return st


def core24(sel):
    tier = {"en": "ref"}
    for t, v in sel["core"]["tiers"].items():
        for l in v["langs"]:
            tier[l["code"]] = t
    assert len(tier) == 25, tier
    heldout = {l["code"]: t for t, v in sel["extension"]["per_tier"].items() for l in v if l["code"] not in tier}
    assert len(heldout) == 42, sorted(heldout)
    from datasets import load_from_disk
    RUNS_CORE24.mkdir(parents=True, exist_ok=True)
    st = translated_arm(sorted(tier), RUNS_CORE24 / "sft_translated.jsonl")

    for name, langs in (("pipeline", tier), ("heldout", heldout)):
        with open(RUNS_CORE24 / f"eval_{name}.jsonl", "w", encoding="utf-8") as h:
            for lang in sorted(langs):
                d = sorted(load_from_disk(f"{DATASET}/test/{lang}"), key=lambda r: int(r["original_id"]))
                assert len(d) == N_TEST, (lang, len(d))
                for r in d:
                    if int(r["original_id"]) in FEW_SHOT_TEST_IDS or r["id"] in BROKEN_TEST_ROWS:
                        continue
                    h.write(json.dumps({"id": r["id"], "lang": lang, "tier": langs[lang], "prompt": prompt_of(r["question"]),
                                        "gold": r["answer_number"]}, ensure_ascii=False) + "\n")

    mg = Counter()
    with open(RUNS_CORE24 / "eval_mgsm_human.jsonl", "w", encoding="utf-8") as h:
        for line in open(CORE_RESULTS / "mgsm_eval_human.jsonl", encoding="utf-8"):
            r = json.loads(line)
            assert r["lang"] in tier, r["lang"]
            if int(r["id"].rsplit("_", 1)[1]) in FEW_SHOT_TEST_IDS:
                continue
            r["tier"] = tier[r["lang"]]
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
            mg[r["lang"]] += 1

    print("translated examples per language:", {l: st[l] for l in sorted(tier)})
    print("dropped:", {k: v for k, v in st.items() if ":" in k} or "none")
    print("MGSM human eval per language:", dict(mg))
    print("tiers:", json.dumps(tier))
    print("held-out languages:", json.dumps(heldout))


def all67(sel):
    langs = ["en"] + sorted(l["code"] for v in sel["extension"]["per_tier"].values() for l in v)
    assert len(langs) == 67, len(langs)
    RUNS_ALL67.mkdir(parents=True, exist_ok=True)
    st = translated_arm(langs, RUNS_ALL67 / "sft_translated.jsonl")
    print("translated examples:", sum(v for k, v in st.items() if ":" not in k), "over", len(langs), "languages")
    print("dropped:", {k: v for k, v in st.items() if ":" in k} or "none")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", required=True, choices=["core24", "all67"])
    a = ap.parse_args()
    {"core24": core24, "all67": all67}[a.layer](language_selection())
