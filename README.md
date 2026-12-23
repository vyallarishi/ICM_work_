# Results: model-written versus translated human solutions for multilingual maths fine-tuning

Result files, verdicts and run scripts for the experiments on fine-tuning three base models (Qwen3-14B-Base,
Mistral-Nemo-Base-2407, gemma-3-12b-pt, text-only) on GSM8K-style problems in 51 languages. The training code is on the
branch `native-vs-sft`. All numbers are accuracy in percent on held-out test problems, one training seed unless stated.

## Folders
| folder | contents |
|---|---|
| `verdicts/` | the scored outcomes, one file per experiment, with confidence intervals |
| `preregistration/` | the bars and comparisons written down before each experiment was scored, with dated addenda |
| `results/first_round_51_languages/` | first round: human (translated), model-written and mixed training sets |
| `results/cleaned_rerun/` | the same comparison after the cleanup described in the addendum of 2026-12-12 (Gemma, Mistral) |
| `results/nllb_2x2/` | four arms on identical rows: who wrote the solution x how it reached the language |
| `results/language_count_pilot/` | 1, 4, 16 and 51 training languages with every problem used once |
| `scripts/` | submit and job scripts as run on the cluster, and the scoring scripts |

Each result file holds the accuracy per language and the per-item correctness of the base model and of every fine-tuned
model scored in that job.

## The four arms of the NLLB comparison
A: solutions written by the model in the target language. B: the model's English solutions translated by NLLB.
C: the human English solutions translated by NLLB. D: the dataset's own translation of the human solutions.

| 51 languages, seed 1 | Mistral | Qwen | Gemma |
|---|---|---|---|
| A | 69.75 | 80.78 | 76.16 |
| B | 65.14 | 80.88 | 73.65 |
| C | 58.31 | 76.49 | 66.93 |
| D | 58.92 | 77.78 | 67.63 |
| B - C (author, same translator) | +6.83 | +4.39 | +6.72 |
| languages where B is above C | 50 of 50 | 50 of 50 | 50 of 50 |
| A - B | +4.60 | -0.10 | +2.51 |

B - C is positive for every student and language. A - B does not hold for Qwen, is negative in the seven languages where
the model writes least reliably, and in the pilot, where A and B have the same variety of solutions, it is
+0.63 [-0.51, +1.76] for Mistral. The results therefore support an effect of who wrote the solutions; they do not
show that writing in the target language is better than translating.

## Status (2026-12-23)
Scored: first round (three students), cleaned rerun (Gemma, Mistral), NLLB comparison (three students), pilot (Mistral).
Not yet scored: second training seed of the NLLB comparison (Mistral, Qwen) and the cleaned rerun for Qwen.
