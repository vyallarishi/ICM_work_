# NLLB 2x2, gemma-3-12b-pt-text, seed 1 (all four arms trained on Rorqual, scored on Narval)

## 51 trained languages, scoring nllbma (67166 prompts, 1317 problems)
| arm | ALL |
|---|---|
| base | 24.52 |
| own_m | 76.16 |
| nllb_own_m | 73.65 |
| translated_m | 67.63 |
| nllb_gold_m | 66.93 |

**L1** own_m - nllb_own_m +2.51 [+1.64, +3.39] (bar >= +0.5) and positive in 39/43 non-English own-routed languages (bar >= 35) -> HOLDS
**L2** nllb_own_m - nllb_gold_m +6.72 [+5.57, +7.90] (author, one translator)
**L3** translated_m - nllb_gold_m +0.70 [-0.23, +1.62] (translator, same human solutions)
own_m - translated_m +8.53 [+7.38, +9.73] (main comparison, matched rows)

mean over languages | all 50 | 43 own-routed | 7 rerouted | positive in (of 50) |
|---|---|---|---|---|
| L1 own_m - nllb_own_m | +2.45 | +4.15 | -7.99 | 40 |
| L2 nllb_own_m - nllb_gold_m | +6.70 | +6.86 | +5.75 | 50 |
| L3 translated_m - nllb_gold_m | +0.75 | +0.68 | +1.19 | 34 |
| main own_m - translated_m | +8.40 | +10.32 | -3.43 | 45 |
English: own_m 85.19, nllb_own_m 79.57, translated_m 70.01, nllb_gold_m 71.91
per-language own_m - nllb_own_m: am -27.9, sw -11.6, cy -9.6, yi -5.5, mn -4.0, lo -3.8, km -3.1, ml -0.8, or -0.8, eu -0.7, uz +0.4, kn +0.4, ta +0.8, ky +1.0, ne +1.1, he +1.4, da +1.4, te +1.8, sq +2.0, pa +2.4, ar +2.5, ka +2.8, ur +2.8, kk +3.3, gu +3.7, hy +4.0, tl +4.1, lt +4.3, hi +4.8, th +5.2, es +5.2, fr +5.5, de +5.5, tr +5.7, ko +6.2, it +6.2, cs +6.3, ru +6.4, pl +6.5, pt +6.6, sk +6.6, bn +6.7, el +7.2, id +7.3, hu +7.6, vi +7.9, nl +8.2, fa +8.3, zh-cn +10.0, ja +10.2
per-language nllb_own_m - nllb_gold_m: min +4.5, max +8.9

## 51 trained languages, scoring nllbmb (67166 prompts, 1317 problems)
| arm | ALL |
|---|---|
| base | 24.49 |
| own_m | 76.04 |
| nllb_own_m | 73.71 |
| translated_m | 67.58 |
| nllb_gold_m | 66.97 |

**L1** own_m - nllb_own_m +2.33 [+1.46, +3.24] (bar >= +0.5) and positive in 39/43 non-English own-routed languages (bar >= 35) -> HOLDS
**L2** nllb_own_m - nllb_gold_m +6.74 [+5.60, +7.93] (author, one translator)
**L3** translated_m - nllb_gold_m +0.61 [-0.29, +1.56] (translator, same human solutions)
own_m - translated_m +8.46 [+7.31, +9.68] (main comparison, matched rows)

mean over languages | all 50 | 43 own-routed | 7 rerouted | positive in (of 50) |
|---|---|---|---|---|
| L1 own_m - nllb_own_m | +2.26 | +4.03 | -8.60 | 39 |
| L2 nllb_own_m - nllb_gold_m | +6.74 | +6.78 | +6.49 | 50 |
| L3 translated_m - nllb_gold_m | +0.67 | +0.54 | +1.44 | 35 |
| main own_m - translated_m | +8.33 | +10.27 | -3.56 | 45 |
English: own_m 85.19, nllb_own_m 79.35, translated_m 70.16, nllb_gold_m 72.36

## 16 never-trained languages (21072 prompts): af az be bg bs ca gl hr mk ms no ro sl sr sv uk
| arm | ALL |
|---|---|
| base | 24.97 |
| own_m | 80.95 |
| nllb_own_m | 75.57 |
| translated_m | 68.28 |
| nllb_gold_m | 68.42 |

L1 own_m - nllb_own_m +5.38 [+4.27, +6.52]; positive in 16/16 languages
L2 nllb_own_m - nllb_gold_m +7.15 [+5.79, +8.52]; positive in 16/16 languages
L3 translated_m - nllb_gold_m -0.13 [-1.30, +1.07]; positive in 7/16 languages
main own_m - translated_m +12.67 [+11.26, +14.10]; positive in 16/16 languages
