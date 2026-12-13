# Stage 5: 50 languages + English, the controls at scale, and chains translated from English

The 38 languages of stage 2 plus 13 new ones from the same quality-gated pool, chosen to rebalance the
resource tiers and to add scripts: pt it nl pl cs (high), ar fa he hi el (mid), ta ne ur (low). Every one has
A ≥ 0.90, so all 13 are predicted native: a one-sided out-of-sample test of the rule. Students:
Qwen3-14B-Base, Mistral-Nemo-Base-2407, gemma-3-12b-pt-text; seed 1. Test: 1,317 problems × 51 languages
(`eval_floor50.jsonl`) and MGSM human.

| arm | completion |
|---|---|
| `translated` | the dataset's translated gold solution |
| `own_unlabelled` | one Qwen chain in the language, picked with the label-free chain check |
| `routed` | A-rule: own if A ≥ τ, else translated (translated for am sw mn cy km eu ky) |
| `random_mix`, `union`, `s_routed_<student>` | as in stage 4; the random-mix share is 7/51 |
| `oracle_<student>` | per language the arm (own or translated) that wins in this stage's main evaluation; built after it |
| `nllb_own` | the Qwen *English* chain of `own_unlabelled`, machine-translated into the language with NLLB-200-3.3B |
| `nllb_gold` | the human English solution, machine-translated with the same NLLB-200-3.3B |

**The chain check** (`common.checked_own_chain`, no gold): a chain is used only if its last line is
`#### <its own parsed answer>` and it is written in the language (non-Latin scripts: at least half of its
letters in the target script; Latin-script languages other than English: under 10% distinctive English
function words). The seeded random pick of the earlier stages is kept where it passes; otherwise a passing
chain is drawn with the same seeded rule; a problem with no passing chain has no own row.

**NLLB arms.** `nllb_translate.py` translates sentence by sentence with `<<…>>` spans, the `####` line and
numbers masked, in up to three passes; `nllb_filter.py` keeps a row only if it passes a strict gate (every
calculator span verbatim, the same numbers, the same final answer, target script, no looping, length within a
band). Rows that fail are dropped, not repaired, so the NLLB arms have fewer rows per language; retention is
written to `runs/nllb_<source>_filter.json` and printed by the scorer.

## Settings of this stage

- Token limit of a training example per student tokenizer: 2,048 for Qwen and Mistral, 1,024 for Gemma.
- An example too long in `translated` or `own_unlabelled` is dropped from every arm (the trainer's `--match`),
  so all arms of a student train on the same problems.
- Before the trainings at 2,048 tokens, 20 steps on the 2,000 longest rows check memory.
- Generation cap at evaluation: 2,048 tokens. The main evaluation is run twice (`main`, `main_rep2`); counts
  such as "native wins in x of 50" are reported for both.

`ORIGINAL=1 bash submit.sh` gives the first run of this stage instead (the settings of stages 1 to 4): no chain
check, limit 1,024 for every student with each arm dropping its own over-length examples, generation cap
1,024, one main evaluation, and `build_sets.py --original`. The two kinds of run must not share a folder:
`FLOOR50_NAME=<name>` chooses the folder under `native_vs_sft/` (default `floor50`) and the adapter folder of
the same name; `build_sets.py` and `submit.sh` stop if the folder holds training files of the other kind.

## Bars (fixed before any training set was built; the settings above were fixed before their runs)

| | hypothesis | bar, per student |
|---|---|---|
| **N1** | the 13 new languages | own − translated > 0 in at least 11 of 13 |
| **N2** | monotone at 50 | Spearman(own − translated, A) ≥ 0.5 over the 50 non-English languages |
| **F4** | routing pays | routed − own ≥ +0.5 and routed − translated ≥ +0.5; in the 7 translated-routed languages mean(routed − own) ≥ +2.0; in the 44 own-routed \|mean(routed − own)\| ≤ 1.0 |
| **R1a**, **R1b** | controls | routed − random_mix ≥ +0.5; routed − union ≥ −0.5 |
| **R1c** | oracle | oracle − routed ≤ +1.0 (the oracle is the per-language argmax of the two pure arms, not an upper bound) |
| R1d | descriptive | s_routed − routed, with the languages where the two rules differ |
| **L1** | the gain is about the language, not the author | own − nllb_own ≥ +0.5 overall, and own > nllb_own in at least 35 of the 44 own-routed languages |
| L2, L3 | descriptive | nllb_own − nllb_gold (author effect under one translator); translated − nllb_gold (translator effect) |
| C1 | descriptive | the 38 languages under 51-language training vs their 38-language training |

## Files

| file | step |
|---|---|
| `build_sets.py` | CPU: every arm except oracle and NLLB, the test set, `coverage50.json` → `<floor50>/runs/` |
| `submit.sh` | `PHASE=main` (build, memory test, three arms, main evaluation twice, MGSM, oracle chain), `PHASE=ctrl`, `PHASE=translate`, `PHASE=nllb` |
| `build_oracle.py` | CPU: `sft_oracle_<student>.jsonl` from the main evaluation |
| `nllb_translate.py`, `nllb_translate.sbatch` | GPU: the two NLLB passes |
| `nllb_filter.py` | CPU: the quality gate of the NLLB rows |
| `score.py` | the bars, with bootstrap CIs → `<floor50>/FLOOR50_RESULTS_s1.md`; `MAIN=main_rep2` scores the second run |

Evaluation results: `<floor50>/results/floor50_<student>_{main,main_rep2,mgsm_human,oracle,ctrl,nllb}_s1.json`.
