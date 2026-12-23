# Pre-registration: the 50-language set (50 + English), the levelled translation arm, and the controls at scale

Written 2026-12-06, before any training set was built or job submitted. Verdicts: HOLDS / FAILS against the bars
below, no re-interpretation. Follows `floor/PREREG_floor.md` (38 languages, all F-bars held at seed 1) and
`fir_round3/PREREG_round3.md` (controls R1a-c held for Qwen and Mistral, R3 held for the Gemma student).

## Frozen inputs (unchanged from the previous rounds)
- τ = **0.830** on A (label-free cross-lingual agreement, `hypotheses/agreement.json`, record full66).
- S thresholds: 0.847 (Qwen3-14B-Base), 0.718 (Mistral-Nemo-Base-2407 and gemma-3-12b-pt-text), from
  `fir_round3/inputs/floor_inputs.json`.
- Recipe: LoRA r16/α32, lr 2e-4, 1 epoch, max_len 1,024, effective batch 32 on 2 H100, seed 20261002+1; q09
  `train_lora.py` / `evaluate.py` unchanged (greedy, exact match). Jobs: `fir_round3/jobs/{cpu,train,eval}.sbatch`.
- Students: Qwen3-14B-Base (the generator), Mistral-Nemo-Base-2407, gemma-3-12b-pt-text. Seed 1.

## Languages: the 38 floor languages + 13 new ones = 51 trained (50 + English)
The 13 were chosen from the 29 remaining languages of the quality-gated pool (`language_selection.json`: CometKiwi
≥ 0.82, MetricX ≤ 5.5, GEMBA ≥ 90, the same gates as the 37), to rebalance the resource tiers (38-set: 8 high /
8 mid / 21 low) and to add scripts the 38 lack (Arabic, Hebrew, Devanagari, Greek, Tamil):

| tier | languages | A (full66) | S | rule's prediction |
|---|---|---|---|---|
| high | pt it nl pl cs | 0.949-0.960 | 0.912-0.927 | native wins |
| mid | ar fa he hi el | 0.922-0.947 | 0.839-0.931 | native wins |
| low | ta ne ur | 0.900-0.919 | 0.844-0.878 | native wins |

Every remaining eligible language has A ≥ 0.900, so this round cannot add below-floor or band cases: the 7
translated-routed languages of the 38-set (am sw mn cy km eu ky) already exhaust the eligible low-A languages.
The 13 are therefore a one-sided out-of-sample test of the rule (all predicted native). The S-rule for the Qwen
student disagrees with the A-rule on two of them: he (S 0.839) and ta (S 0.844) fall below 0.847 and are routed
to translated by S; the Mistral/Gemma S-rule routes only am to translated.

## Arms (one row per (language, problem) pool with a usable completion; 7,473 problems per language)
| arm | completion |
|---|---|
| `translated` | the dataset's machine-translated human solution (38-set rows unchanged; new rows from `runs_all67/sft_translated.jsonl`) |
| `own_unlabelled` | one random Qwen chain in the language (38-set rows unchanged; new rows via `build_arms.own_chain`, same seed rule) |
| `routed` | A-rule: own if A ≥ τ else translated. Translated-routed: am sw mn cy km eu ky (7 of 51) |
| `random_mix` | per example: translated with probability 7/51 = 0.137 (the A-route's translated share), else own; per-example seed `mix-<id>` |
| `union` | translated AND own for every pool (2×) |
| `s_routed_<student>` | S-rule at the student's frozen threshold |
| `oracle_<student>` | per language the arm (own or translated) that wins on the test set in this round's main evaluation; built after that evaluation, test-set oracle by construction |
| `nllb_own` (**levelled**) | the Qwen *English* chain of `own_unlabelled` (en rows), machine-translated into the language with NLLB-200-3.3B |
| `nllb_gold` | the human English solution (en rows of `translated`), machine-translated with the same NLLB-200-3.3B |

NLLB translation (`nllb_translate.py`): sentence-level, with `<<…>>` spans, the `####` line and all numbers replaced
by placeholders and restored afterwards; units without letters bypass the translator (fixes the hallucination seen in
the Nov 20 test on placeholder-only lines). Rows whose final-answer placeholder is lost get the original `####` line
appended; per-language fidelity rates are recorded in `runs/nllb_<source>_fidelity.json` and reported, not used to
filter. Prompts are the dataset's own MT questions, so within a language only the solution differs between arms.

## Test sets
- `eval_floor50.jsonl`: GSM8K test (1,317 problems) × 51 languages; the 38-set rows from `floor/runs/eval_floor.jsonl`
  (groups core/below/band) + the 13 new languages' rows from `runs_core24/eval_heldout.jsonl` (group `new`).
- `eval_mgsm_human.jsonl`: unchanged (248 × 11, human translations).
Noise floor: about 0.5 points overall, about ±1.5 points per language at n = 1,317. Comparisons are made within one
evaluation job wherever a bar needs them (main, controls, levelled, oracle evaluations each include the arms they compare).

## Bars
**N1 (the 13 new languages, out of sample).** own − translated > 0 in at least 11 of 13 new languages, for each
student. Prediction: HOLDS for all three.

**N2 (monotone at 50).** Spearman(own − translated, A) ≥ 0.5 over the 50 non-English languages, each student.
Prediction: HOLDS.

**R1a/R1b/R1c at 50** (as in round 3): routed − random_mix ≥ +0.5; routed − union ≥ −0.5; oracle − routed ≤ +1.0,
each student, overall accuracy on `eval_floor50`. Prediction: HOLDS for all three students. **R1d**: s_routed −
routed, descriptive, with the per-language view of he and ta for the Qwen student.

**F4 at 50 (routing payoff).** routed − own_unlabelled ≥ +0.5 and routed − translated ≥ +0.5; in the 7
translated-routed languages mean(routed − own) ≥ +2.0; in the 44 own-routed |mean(routed − own)| ≤ 1.0.
Prediction: HOLDS; the overall margin over own shrinks relative to the 38-set (7/51 rerouted instead of 7/38).

**L1 (levelled: the gain is about the language, not the author).** own_unlabelled − nllb_own ≥ +0.5 overall for
each student, and own − nllb_own > 0 in at least 35 of the 44 own-routed languages. Prediction: HOLDS. If it FAILS,
the native advantage is explained by Qwen-authored solutions rather than by generation in the language, and the
paper's claim must be restated accordingly.

**L2 (author effect under a matched translator, descriptive).** nllb_own − nllb_gold overall and per language. No bar.

**L3 (translator effect, descriptive).** translated − nllb_gold overall and per language (the dataset's MT vs NLLB on
the same human solutions). No bar; reported so that L1 is read against the right baseline.

**C1 (does adding 13 languages cost the 38?)** Per-language accuracies of the 38-set languages under the 51-language
training vs the 38-language training of Oct 24 (same arms, same recipe). Descriptive; expected within ±1 point overall.

## Decision rule
- N1, N2, F4 and R1a-c hold → the main claim stands at 50 languages; L1 decides whether it can be stated as "native
  generation" rather than "Qwen-authored data".
- N1 fails for any student → the rule's native side is not reliable at A ≥ 0.90 for that student; report, do not refit.
- R1c fails → the oracle gap is real at scale; report the languages that carry it (the rule-analysis boundary table).

## Addendum 2026-12-06 (written after the two NLLB passes started, before any NLLB arm was trained)
The NLLB arms train only on rows that pass a strict per-row gate (`filter_nllb.py`, run as a CPU job between
translation and training; the training jobs' dependencies were re-pointed to it): every `<<…>>` span verbatim; the
multiset of number tokens identical; the `####` line present exactly once, last, with the same answer; no leftover
placeholder; majority of letters in the target script (Latin targets: not ≥ 90% copied from the English); no looping
(repeated 4-grams beyond the source's own); alphabetic length ratio within a per-script band. Rows that fail are
dropped, not repaired; the unfiltered file is kept as `sft_nllb_<source>_raw.jsonl` and per-language retention is in
`runs/nllb_<source>_filter.json`. Consequence: the NLLB arms have fewer rows per language than `own`/`translated`
(first languages: 64-81% kept); L1-L3 are read with the retention table beside them, and a language under 50%
retention is flagged in the results. The gate is the same for both NLLB sources, so L2 stays a matched comparison.

## Addendum 2026-12-08 (before any NLLB arm was trained)
The Dec 6 pass kept 64% (Qwen source) / 69% (human source) of rows at the gate, with ja 24%, ne 23%, eu 32%, zh-cn
39%, fa 49% because NLLB mangles the `[k]` tags in those scripts. A placeholder-style test (`nllb_placeholder_test.py`,
300 chains × 10 languages × 5 styles) found `[k]` already the best style (44% strict pass vs ≤ 20% for the others).
The translation is therefore re-run with a two-pass scheme: pass 1 as before plus digit/bracket normalisation of the
output before restoring tags; rows failing the gate are re-translated with only the `<<…>>` spans and the `####` line
masked (numbers left in the text) and gated again. Rows failing both are dropped by the filter. Languages: the 50 of
this round only. The gate itself is unchanged.

## Cost (from measured Nov 19-20 runs, scaled ×1.34 for 381k examples)
Per training on 2 H100: Qwen ≈ 12 h, Gemma ≈ 10 h, Mistral ≈ 8.5 h; union ≈ 2×. 27 trainings ≈ 600 GPU-hours;
18 evaluations ≈ 60 GPU-hours; 2 NLLB passes ≈ 6 GPU-hours. Builder: CPU, minutes.

## Addendum 2026-12-08 (b): sentence-level mix (pass 3) and the smoke quality test, before the full NLLB run
Smoke test of the two-pass scheme (job 28814986, 200 problems x 12 languages, `runs/nllb_smoke_v1/`): the strict gate
kept 25.0% (ja) to 80.5% (de) of the Qwen-source rows; the kept human-source rows score 74.2 round-trip chrF against
73.0 for the trusted translation of the same problems (`nllb_quality_check.py`). Most failures are a single sentence
whose placeholders or numbers were damaged. Added before the full run: rows that fail both passes get a
sentence-level mix (each sentence takes its pass-1 translation if it kept its placeholders and numbers, else its
pass-2 one; no new translation), and the mix must pass the same unchanged gate. The gate itself is not relaxed.
Per-language retention and the round-trip score are reported with the levelled bars.

## Addendum 2026-12-12: v2 training files and settings after the independent code review
Source: `../review_code/REVIEW_REPORT.md` (findings 1, 2, 3, 9, 10). Written before any v2 job is submitted. The v1
results stay on record in `FLOOR50_RESULTS_s1.md`; v2 is reported next to them, and the bars N1, N2, F4 are unchanged.
1. **Same rows in every arm, longer limit.** v1 dropped every example over 1,024 tokens, differently per arm and
   student (Qwen 8,898 translated / 11,562 own; Mistral 13,071 / 15,213; Gemma 16 / 1). v2 trains with `--match`
   (an id too long in translated or own is dropped from every arm) and `--max-len 2048` for Qwen and Mistral; Gemma
   keeps 1,024 (its v1 translated adapter is reused). A 20-step smoke on the 2,000 longest rows checks memory first.
2. **own_unlabelled rebuilt with a label-free chain test** (`floor50/lib/chain_filter.py`, branch fir-labelling): the
   chain must end in `#### <its own parsed answer>` and be in the language (non-Latin scripts: at least half of the
   letters in the target script; Latin-script languages: under 10% distinctive English function words). The v1 pick
   is kept where it passes; otherwise a passing chain is drawn with the same seeded rule. No gold is used. On the v1
   file the test rejects 31.4% of Tamil, 30.2% of Yiddish, 17.3% of Hebrew, 14.0% of Albanian, 13.4% of Arabic rows.
   translated is unchanged; routed follows the unchanged A-route.
3. **Evaluation.** Generation cap 2,048 tokens (was 1,024). Each student's v2 arms are evaluated twice
   (`mainv2a`, `mainv2b`); counts such as "native wins in x of 50" are reported for both runs. `mainv2a` also scores
   the v1 own/routed (and translated) adapters in the same job, so v1 and v2 are compared within one job.
4. **Reading.** If v2 changes the sign of own − translated in a language relative to v1 by more than the two-run
   spread, the v2 value is the one reported and the change is listed. R1c (oracle) is restated as "per-language
   argmax of the two pure arms", not an upper bound.

## Addendum 2026-12-15 (before any NLLB arm was trained): the levelled arms on identical rows

Reason: the code audit (review_code/REVIEW_REPORT.md, finding 4) showed that the NLLB files had no English rows, about
20% fewer rows than own/translated, and an easier subset of problems, so L1 could not be attributed to the language path.

1. **Four arms, identical ids** (`build_nllb_matched.py`): `own_m`, `nllb_own_m`, `translated_m`, `nllb_gold_m`. Per
   language only the problems present in all four sources are kept (both NLLB gates passed): 272,467 rows per arm, 70.9%
   of rows on average; under 50%: eu, ja, ne. The NLLB files get English rows: the texts NLLB translated from. 3
   problems whose English chain was replaced by the chain test are dropped everywhere.
2. **Training and evaluation** as in the 2026-12-12 addendum (max_len 2048 Qwen/Mistral, 1024 Gemma; rows too long in
   any of the four files dropped from all; cap 2,048 tokens; two evaluations, `nllbma` and `nllbmb`). Seed 1.
3. **Bars.** L1 = own_m - nllb_own_m >= +0.5 overall and positive in >= 35 of the 43 NON-English own-routed languages
   (English is the same text in both arms; the number 35 is unchanged). L2 = nllb_own_m - nllb_gold_m and
   L3 = translated_m - nllb_gold_m stay descriptive. The registered prediction for L1 ("HOLDS") is unchanged.
4. **Scope.** Only the solutions are re-translated. Questions and test items stay the dataset's translation in every arm.
   The matched set favours problems that NLLB translates cleanly; `nllbma` also scores the full-data own/translated
   adapters where they exist, to show what the smaller set costs.

## Addendum 2026-12-15 (b) (before any NLLB arm was trained): repair after an independent data audit

An independent audit of the four matched files (scripts and outputs in review_nllb/) found faults the gate had missed:
leading decimal points lost (`.8` -> `8`) and en-dash minus signs deleted, in 5.8% of nllb_gold_m and 0.15% of nllb_own_m
rows (this would have inflated L2 and L3); and layout added by the pipeline (no blank lines, stray spaces).

1. `nllb_repair.py`, applied in `build_nllb_matched.py`: damaged rows are dropped from all four files; the source's blank
   lines, indentation and spacing are restored; no words are added. New size: 256,835 identical rows per arm (was
   272,467), 66.7% of rows per language on average; under 50%: ja 23.5%, ne 31.2%, eu 43.7%.
2. All four files are written in the same order, so one seed gives every arm the same example order.
3. **zh-cn:** NLLB's vocabulary lacks some Chinese characters and drops them silently. zh-cn stays in training; L1-L3 are
   also reported without it, and without zh-cn, ja, ne, eu. Means over the 43 own-routed and the 7 rerouted languages
   are reported beside the overall figure. The L1 bar is unchanged.
4. **Wording of L1.** L1 compares solving the translated question in the language with solving it in English and translating
   with NLLB. If it HOLDS: in-language solutions beat NLLB translations of the same model's English solutions (not: any
   translation); if L3 is as large as L1, a weak translator could explain it. If it FAILS: no advantage over translated
   English chains in this setup; since in-language chains are less often correct (about 83% vs 94%), a run on rows where
   both are correct is needed before saying that only the author matters.
