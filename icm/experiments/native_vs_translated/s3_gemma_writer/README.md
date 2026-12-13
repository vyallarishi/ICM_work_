# Stage 3: does the floor move with the writer model?

The same 25 core languages, but the own chains are written by Gemma-3-12B, whose chains are much less often
correct than Qwen's. If the floor is a property of the writer's competence per language, the same frozen τ
applied to Gemma's own agreement should predict, language by language, where Gemma-written data loses to
translation. Arms: `gemma_own_unlabelled`, `gemma_routed` (Gemma chain where A_gemma ≥ τ, translated below),
`gemma_gold_filtered`; the stage-1 `translated` adapter is scored in the same evaluation. Students: Qwen3-14B-Base,
Mistral-Nemo-Base-2407; seed 1. A_gemma is computed by the build job on the Gemma record (jury = the other 24
Gemma languages) and is not inspected before the arms are built.

## Bars (24 non-English core languages; fixed before the Gemma statistics were computed)

| | hypothesis | bar, per student |
|---|---|---|
| **G1** | the floor predicts the sign across writers | sign(gemma_own − translated) = sign(A_gemma − τ) in at least 18 of 24 languages |
| **G2** | monotone in the writer's competence | Spearman(gemma_own − translated, A_gemma) ≥ 0.5 |
| **G3** | routing | gemma_routed − max(gemma_own, translated) ≥ +0.5 overall; not evaluated if fewer than 3 languages are on either side of τ |
| G4 | descriptive | gemma_gold − gemma_own; native wins in how many languages; MGSM human |

## Files

| file | step |
|---|---|
| `agreement.py` | CPU job: A and S on the Gemma record → `gemma/agreement_gemma.json` |
| `build_sets.py` | CPU: the three arms and `coverage.json` → `gemma/runs/` |
| `submit.sh` | `STEP=build`; `STEP=train`: 6 trainings and 2 evaluations |
| `score.py` | the bars → `gemma/GEMMA_RESULTS_<tag>.md` |
| `pooled_thresholds.py` | both writers pooled: thresholds on A, S and chain correctness that best separate the sign of the gain. Its pooled S thresholds (0.847 for the Qwen student, 0.718 for Mistral) are frozen for stages 4 and 5 |
| `bootstrap_cis.py` | paired problem-clustered bootstrap CIs for the arm differences of stages 1 to 3 → `analysis/ci_bootstrap.md` |

Evaluation results: `gemma/results/gemma_<student>_{pipeline,mgsm_human}_s<seed>.json`.
