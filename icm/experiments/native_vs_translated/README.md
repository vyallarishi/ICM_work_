# Native vs translated: when does training on the model's own chains beat training on translated solutions?

A student model is fine-tuned (LoRA, the q09 recipe) on GSM8K in many languages. For each
(language, problem) the training solution is either the dataset's **translated** gold solution or
one of the **model's own chains** written in that language, with no label. The question: which
source is better in which language, and can a label-free statistic of the generated chains tell
beforehand?

Six stages, in the order they were run. Each stage's pass/fail bars were fixed before it ran; they
are in the stage's README and in the scorer's docstring, and every scorer prints `HOLDS` / `FAILS`
against them. The scorers write their reports next to the data, outside git; the reports name the
dated pre-registration notes (`PREREG_*.md`) that are kept with the data and state the same bars.

| stage | folder | what | trained languages |
|---|---|---|---|
| 1 | [s1_core25/](s1_core25/) | the two sources on the core languages; the agreement statistic A and its threshold τ; the H-bars | 24 + English |
| 2 | [s2_floor38/](s2_floor38/) | 13 more languages chosen by the frozen rule (5 below τ, 8 just above); the routed arm | 38 |
| 3 | [s3_gemma_writer/](s3_gemma_writer/) | the same rule with a second writer model (Gemma-3-12B chains) | 25 |
| 4 | [s4_controls/](s4_controls/) | controls for the routed arm (random mix, union, oracle) and a third student | 38 |
| 5 | [s5_floor51/](s5_floor51/) | 13 more languages; the controls at scale; chains machine-translated from English (NLLB) | 50 + English |
| 6 | [s6_rule_analysis/](s6_rule_analysis/) | where each language sits relative to the rule's boundary (analysis of stages 1 to 4, nothing trained) | |

## Words

**arm**: one training set. Arms of one stage are built for the same languages and problems and
differ only in the solution text (an arm has no row where it has no usable solution).
`translated`: the dataset's translated gold solution. `own_unlabelled`: one of the writer model's
own chains in the language, picked at random, never checked against gold. `gold_filtered`: one own
chain whose answer equals gold (upper bound on correctness). `routed`: per language, own chains
where A ≥ τ, translated solutions below.

**A, agreement**: for a language, the share of problems where its plurality answer matches the
majority of the other languages' pluralities in the same generation record. No gold.

**S, self-consistency**: the mean share of a pool's chains that give its plurality answer. No gold.

**τ = 0.830**: the value of A that best separates "own chains win" from "translated wins" on the
core 24 languages for the Qwen student. Fitted once in stage 1, frozen afterwards.

**student**: the model that is fine-tuned (Qwen3-14B-Base, Mistral-Nemo-Base-2407,
gemma-3-12b-pt-text). **writer**: the model whose chains are the training data (Qwen3-14B-Base;
Gemma-3-12B in stage 3).

## Running a stage

Every stage has a `submit.sh`. It only checks its jobs with `sbatch --test-only` unless `SUBMIT=1`
is set, and it writes the ids of submitted jobs to the stage's `logs/SUBMITTED.txt`.

```bash
STEP=build bash s2_floor38/submit.sh            # dry run: what would be submitted
SUBMIT=1 STEP=build bash s2_floor38/submit.sh   # submit
python -m icm.experiments.native_vs_translated.s2_floor38.score s1   # login node, seconds
```

The jobs are the same three for every stage ([jobs/](jobs/)): `cpu.sbatch` (any CPU step),
`train.sbatch` (q09 `train_lora.py`), `eval.sbatch` (q09 `evaluate.py`). GPU jobs bill `ACCOUNT`
(default `rrg-zhijing`), CPU jobs `CPU_ACCOUNT` (default `def-zhijing`); `GPU_TYPE` defaults to
`h100`. Everything shared by the Python scripts is in [common.py](common.py).

Training recipe, identical in every stage: LoRA r=16, α=32 on all linear layers, lr 2e-4, 1 epoch,
effective batch 32, seed 20261002 + seed number. Evaluation: greedy decoding, exact match, all arms
of a comparison in one job. Two settings differ by stage:

| | stages 1 to 4 | stage 5 |
|---|---|---|
| token limit of a training example | 1,024; each arm drops its own longer examples | 2,048 for Qwen and Mistral, 1,024 for Gemma; an example too long in `translated` or `own_unlabelled` is dropped from every arm |
| own chain for a problem | random usable chain | random usable chain that passes the label-free chain check |
| generation cap at evaluation | 1,024 tokens | 2,048 tokens, main evaluation run twice |

Stage 5 can also be run with the settings of stages 1 to 4 (`ORIGINAL=1`, see its README).

## Where the data is

Nothing below is in git. Two roots, both set by environment variables ([common.py](common.py)):

| | default | holds |
|---|---|---|
| `ICM_DATA_DIR` | `~/multilingual_icm/data` | `findings/runs_core24/`, `findings/runs_all67/`, `findings/results/` (stage 1); `native_vs_sft/<stage folder>/runs/` (training and test files), `results/` (evaluation JSONs), `logs/` |
| `ICM_SCRATCH_DIR` | `$SCRATCH/multilingual-icm` | `results/<record>/` (generated chains), `assets/datasets/gsm8k-106/`, `assets/models/<name>/`, `results/<stage>/adapters_<student>/` |

Stage folders under `native_vs_sft/`: `hypotheses` (1), `floor` (2), `gemma` (3), `fir_round3` (4),
`floor50` (5), `rule_analysis` (6).

Inputs that this folder does not build: the generation records (`generation/`, and
`handoff/experiments/1_gemma_generation/` for Gemma; set `RECORD_GEMMA` to the folder name of the
Gemma record), the dataset and the model weights, `findings/results/mgsm_eval_human.jsonl` (MGSM
human translations in the q09 row format) and, for stage 1's out-of-sample bar, the q09 results on
the 37-language pilot.

`Q11_OUT_DIR=<folder>` makes the scorers write their reports there instead of next to the data.
