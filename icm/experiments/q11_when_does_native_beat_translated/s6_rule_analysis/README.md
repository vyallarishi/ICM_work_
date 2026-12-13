# Stage 6: the routing rule and where each language sits relative to its boundary

An analysis of the result files of stages 1 to 4; nothing is trained or re-evaluated. Per language: the gain
own − translated with a paired bootstrap CI (10,000 resamples), the rule's choice, the choice of a test-set
oracle and what a wrong choice costs; then how the rule would behave at other thresholds, for other students
and for the Gemma writer, and how the routed model's gain decomposes by language. No bars: descriptive.

Run in this order (each script reads the tables of the earlier ones from `rule_analysis/`):

| file | writes (in `rule_analysis/`) |
|---|---|
| `chain_correctness.py` | CPU job, reads both records: `chain_correctness.json`, the share of correct usable chains per language |
| `checks.py` | `checks.md`: the inputs agree with each other and with the stored accuracies |
| `boundary_table.py` | `boundary_floor38.{csv,md}`, `boundary_core24_heldout.{csv,md}`: one row per language |
| `bands.py` | `bands.{csv,md}`, `boundary_dotplot*.png`: languages grouped by distance from τ |
| `rule_errors.py` | `rule_errors.{csv,md}`: where the rule picks the lower arm, and the cost |
| `threshold_sweep.py` | `sweep_curves.csv`, `sweep_summary.{json,md}`, `sweep.png`: every threshold on A, S, chain correctness, web share |
| `student_dependence.py` | `student_dependence.{json,md}`: the best threshold per student, with intervals |
| `gemma_generator.py` | `gemma_boundary.{csv,md}`, `gemma_sweep.{csv,png}`, `a_inflation.{md,png}`: the same for Gemma-written chains |
| `decomposition.py` | `decomposition.{csv,md,png}`: the routed model against the pure arms, per language |
| `common.py` | loaders, bootstrap, statistics and a small PIL plotting helper |

All but the first take seconds to half a minute on a login node:
`python -m icm.experiments.q11_when_does_native_beat_translated.s6_rule_analysis.<script>`.
The first is a CPU job:
`CMD="python -u -m icm.experiments.q11_when_does_native_beat_translated.s6_rule_analysis.chain_correctness" sbatch --account=<account> --mem=16G ../jobs/cpu.sbatch`
(with `REPO` set to this checkout if it is not `~/multilingual_icm/ICM_work_`).

In `boundary_core24_heldout.{csv,md}` languages with exactly equal A (fr and zh-cn) are ordered by Python's set
order, which changes between runs unless `PYTHONHASHSEED` is fixed. The gains do not depend on it; the bootstrap
interval bounds of that table move by up to about 0.15 points, because the random draws are consumed in row order.
