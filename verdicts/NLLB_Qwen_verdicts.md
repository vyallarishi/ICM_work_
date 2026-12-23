# NLLB 2x2, Qwen3-14B-Base, seed 1 (all four arms trained and scored on Narval)

## 51 trained languages, scoring nllbma (67166 prompts, 1317 problems)
| arm | ALL |
|---|---|
| base | 60.12 |
| own_m | 80.78 |
| nllb_own_m | 80.88 |
| translated_m | 77.78 |
| nllb_gold_m | 76.49 |

**L1** own_m - nllb_own_m -0.10 [-0.77, +0.59] (bar >= +0.5) and positive in 31/43 non-English own-routed languages (bar >= 35) -> FAILS
**L2** nllb_own_m - nllb_gold_m +4.39 [+3.43, +5.33] (author, one translator)
**L3** translated_m - nllb_gold_m +1.29 [+0.59, +1.97] (translator, same human solutions)
own_m - translated_m +3.00 [+2.14, +3.88] (main comparison, matched rows)

mean over languages | all 50 | 43 own-routed | 7 rerouted | positive in (of 50) |
|---|---|---|---|---|
| L1 own_m - nllb_own_m | -0.16 | +1.34 | -9.43 | 31 |
| L2 nllb_own_m - nllb_gold_m | +4.39 | +4.52 | +3.55 | 50 |
| L3 translated_m - nllb_gold_m | +1.31 | +1.23 | +1.79 | 41 |
| main own_m - translated_m | +2.91 | +4.63 | -7.67 | 41 |
English: own_m 90.51, nllb_own_m 87.55, translated_m 83.07, nllb_gold_m 82.92
per-language own_m - nllb_own_m: am -28.3, sw -12.8, yi -12.8, cy -12.6, lo -4.8, mn -4.6, km -2.9, eu -2.5, ml -2.4, or -2.4, da -2.3, ky -2.2, ka -2.1, kn -1.1, te -0.9, gu -0.8, ar -0.6, ne -0.1, uz +0.0, ur +0.3, hy +0.3, tl +0.5, lt +0.5, sq +0.7, th +0.8, he +0.8, pa +1.1, kk +1.1, it +1.3, ta +1.9, hi +2.1, sk +2.4, vi +2.8, bn +3.2, de +3.3, hu +3.3, pt +3.4, cs +3.5, pl +3.6, fr +3.7, tr +3.9, ru +4.0, nl +4.0, el +4.1, es +4.2, fa +4.3, ko +4.6, id +4.8, zh-cn +5.0, ja +8.5
per-language nllb_own_m - nllb_gold_m: min +1.7, max +6.6

## 51 trained languages, scoring nllbmb (67166 prompts, 1317 problems)
| arm | ALL |
|---|---|
| base | 60.03 |
| own_m | 80.77 |
| nllb_own_m | 80.97 |
| translated_m | 77.60 |
| nllb_gold_m | 76.44 |

**L1** own_m - nllb_own_m -0.19 [-0.85, +0.52] (bar >= +0.5) and positive in 32/43 non-English own-routed languages (bar >= 35) -> FAILS
**L2** nllb_own_m - nllb_gold_m +4.52 [+3.55, +5.45] (author, one translator)
**L3** translated_m - nllb_gold_m +1.15 [+0.45, +1.84] (translator, same human solutions)
own_m - translated_m +3.18 [+2.29, +4.10] (main comparison, matched rows)

mean over languages | all 50 | 43 own-routed | 7 rerouted | positive in (of 50) |
|---|---|---|---|---|
| L1 own_m - nllb_own_m | -0.25 | +1.28 | -9.67 | 32 |
| L2 nllb_own_m - nllb_gold_m | +4.53 | +4.69 | +3.58 | 50 |
| L3 translated_m - nllb_gold_m | +1.19 | +1.15 | +1.40 | 45 |
| main own_m - translated_m | +3.09 | +4.81 | -7.48 | 41 |
English: own_m 90.58, nllb_own_m 87.62, translated_m 83.07, nllb_gold_m 83.75

## 16 never-trained languages (21072 prompts): af az be bg bs ca gl hr mk ms no ro sl sr sv uk
| arm | ALL |
|---|---|
| base | 64.26 |
| own_m | 86.41 |
| nllb_own_m | 83.26 |
| translated_m | 79.43 |
| nllb_gold_m | 78.49 |

L1 own_m - nllb_own_m +3.16 [+2.24, +4.13]; positive in 16/16 languages
L2 nllb_own_m - nllb_gold_m +4.77 [+3.61, +5.96]; positive in 16/16 languages
L3 translated_m - nllb_gold_m +0.94 [-0.02, +1.87]; positive in 16/16 languages
main own_m - translated_m +6.99 [+5.88, +8.10]; positive in 16/16 languages
