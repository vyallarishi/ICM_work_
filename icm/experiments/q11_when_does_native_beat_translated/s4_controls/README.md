# Stage 4: is it the routing, or would any mix do? A third student

On the 38-language set of stage 2, seed 1. Control arms, built from the stage-2 `translated` and
`own_unlabelled` files:

| arm | completion |
|---|---|
| `random_mix` | per example: translated with probability 0.184 (the routed arm's translated share), else own; fixed per-example seed |
| `union` | translated AND own for every problem (twice the examples) |
| `oracle_<student>` | per language, the source that won on the test set at seed 1 for that student (Qwen, Mistral) |
| `s_routed_<student>` | per language, own if S ≥ the student's frozen threshold (0.847 Qwen, 0.718 Mistral and Gemma), else translated; trained only with `INCLUDE_S=1` |

The evaluations of Qwen and Mistral also score the stage-2 adapters, so every comparison is within one job.
gemma-3-12b-pt-text is trained on `translated`, `own_unlabelled`, `routed` and `random_mix` as a third student.

`inputs/floor_inputs.json` holds the frozen per-language inputs of the 38-language set: S, A, the A-route,
the S thresholds and S-routes, the seed-1 oracle routes and the random-mix share.

## Bars (overall accuracy on the 38-language test; fixed before any set was built)

| | hypothesis | bar |
|---|---|---|
| **R1a** | routing, not blending | routed − random_mix ≥ +0.5 |
| **R1b** | routing is not worse than both sources at twice the data | routed − union ≥ −0.5 |
| **R1c** | the label-free rule is within a point of the test-set oracle | oracle − routed ≤ +1.0 |
| R1d | the S-rule | s_routed − max(own, translated) ≥ +0.5 and s_routed − routed ≥ −0.5 (needs `INCLUDE_S=1`) |
| **R3** | third student (Gemma) | Spearman(own − translated, S) ≥ 0.5 over the 37 non-English languages, and routed − max(own, translated) ≥ +0.5 |

## Files

| file | step |
|---|---|
| `build_controls.py` | CPU: the control arms → `fir_round3/runs/` |
| `submit.sh` | build → trainings → evaluations, one chain |
| `score.py` | the bars, with bootstrap CIs → `fir_round3/CONTROLS_RESULTS_s1.md` |

Evaluation results: `fir_round3/results/ctrl_<student>_{floor,mgsm_human}_s1.json` (Qwen, Mistral) and
`floor_gemma-3-12b-pt-text_{floor,mgsm_human}_s1.json`.
