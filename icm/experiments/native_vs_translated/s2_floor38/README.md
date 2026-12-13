# Stage 2: the floor, tested where it bites, and the routed arm

Stage 1 had only four languages at or below τ. This stage adds 13 extension languages chosen by the frozen
rule and trains on 38 languages: the core 25, five **below the floor** (am, mn, cy, km, ky: A < τ) and eight
in the **band** just above it (yi, ka, lo, or, ml, kk, gu, pa: 0.83 ≤ A < 0.90). None of the 13 was used to
fit τ. Arms: `translated`, `own_unlabelled`, `routed` (translated for sw, eu and the five below-floor
languages; own chains for the other 31). Students: Qwen3-14B-Base, Mistral-Nemo-Base-2407; seed 1.
Test: 1,317 problems × 38 languages (`eval_floor.jsonl`) and MGSM human.

## Bars (fixed before any training set was built)

| | hypothesis | bar, per student |
|---|---|---|
| **F1** | below the floor, translated wins | own − translated < 0 in at least 4 of the 5 below-floor languages |
| **F2** | the band is the edge | own − translated ≥ 0 in at least 5 of the 8 band languages, and the band's mean gain is smaller than the mean gain over core languages with A ≥ 0.90 |
| **F3** | monotone | Spearman(own − translated, A) ≥ 0.5 over the 37 non-English languages |
| **F4** | routing pays | overall: routed − own ≥ +0.5 and routed − translated ≥ +0.5; in the 7 translated-routed languages mean(routed − own) ≥ +2.0; in the 31 own-routed languages \|mean(routed − own)\| ≤ 1.0 |
| F5 | descriptive | the same gains against S and log web share; MGSM human for all arms |

Decision rule: F1, F3 and F4 hold → the floor is confirmed where it bites and the rule buys accuracy over both
pure strategies; F4 fails → report the predictor, drop the routing claim; F1 fails → the floor is not where τ says.

## Files

| file | step |
|---|---|
| `build_sets.py` | CPU: the three arms, the test set and `coverage.json` (routes, A, counts) → `floor/runs/` |
| `submit.sh` | `STEP=build`; `STEP=train`: 6 trainings and 2 evaluations |
| `score.py` | the bars → `floor/FLOOR_RESULTS_<tag>.md` |

Evaluation results: `floor/results/floor_<student>_{floor,mgsm_human}_s<seed>.json`.
