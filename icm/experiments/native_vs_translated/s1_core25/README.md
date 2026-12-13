# Stage 1: the core languages and the H-bars

Students Qwen3-14B-Base and Mistral-Nemo-Base-2407 are fine-tuned on English + the 24 core languages
(7,473 problems each) with three arms: `translated`, `own_unlabelled`, `gold_filtered`. Test sets: the core
test (1,317 problems × 25 languages), MGSM human translations, and the 42 extension languages that were not
trained on (transfer).

`gain(L)` = accuracy(own_unlabelled) − accuracy(translated) in language L, seed means.
Correctness premium = gold_filtered − own_unlabelled; distribution premium = own_unlabelled − translated.

## Bars (fixed before `agreement.py` or `score.py` ran)

| | hypothesis | data | bar |
|---|---|---|---|
| **H1a** | gain follows agreement (in sample) | core 24, A from the 67-language record | Spearman(gain, A) ≥ 0.5 for Qwen and Mistral; τ is fitted here on the Qwen student |
| **H1b** | the rule transfers to new languages and other students | the 23 languages only in the 37-language pilot (q09 results; Qwen, Mistral, Gemma), A from the 37-language record, τ frozen | Spearman(gain, A) ≥ 0.5 for at least 2 of 3 students, and every language with gain < 0 has A < τ + 0.02 for all three |
| **H1c** | transfer to languages never trained on | the 42 held-out languages | Spearman(transfer gain, A) ≥ 0.5 for both students, and every language with negative gain is in the bottom third of A |
| H1d | descriptive | every set | rank correlation of gain with A, S and log10 web share |
| **H2a** | distribution vs correctness, per language | Qwen core-24, Mistral core-24 (gold seed 1 only), Qwen and Gemma on the 37-language pilot | Spearman(correctness premium, A) ≤ −0.3 and Spearman(distribution premium, A) ≥ 0.5 in at least 3 of the 4 settings |
| **H2b** | the flip | Qwen student, core-24 and the 37-language pilot | in the bottom-A quartile the mean correctness premium exceeds the mean distribution premium, in the top-A quartile the reverse; in both settings |
| **H4** | transfer gain | the 42 held-out languages | overall gain > 0 with ≥ 30/42 languages positive, both students |
| H7 | descriptive | core 24 | Spearman(English-leak rate of own chains, gain); predicted ≤ −0.3 |

Decision rule: H1b and H1c hold → the label-free rule is validated out of sample; exactly one holds →
reportable with the failing case as a limitation; neither → the advantage is not predictable from agreement.

## Files

| file | step |
|---|---|
| `build_dataset_sets.py` | CPU: the `translated` arm and the test sets, from the dataset (`--layer core24`), and the translated arm for all 67 languages (`--layer all67`, used by stages 2 and 5) |
| `build_own_arms.py` | CPU: `own_unlabelled` and `gold_filtered` from the Qwen record |
| `submit.sh` | `STEP=build`, `STEP=train` (trainings and evaluations), `STEP=score` |
| `agreement.py` | CPU job: A and S per language for the 67- and 37-language Qwen records → `hypotheses/agreement.json` |
| `arm_text_stats.py` | CPU: per-language text statistics of the three arms → `native_vs_sft/arm_text_stats.json` |
| `score.py` | the bars → `hypotheses/HYPOTHESIS_RESULTS.md`, `hypothesis_results.json` (holds τ) |

Evaluation results: `findings/results/core24_<student>_<test set>_<tag>.json`, tag `gold` for the translated
adapters and `wave2` (Qwen) or `wave2a` (Mistral) for the own-chain adapters. `score.py` reads every tag;
`s3_gemma_writer/bootstrap_cis.py` and `s6_rule_analysis/boundary_table.py` read these names.
