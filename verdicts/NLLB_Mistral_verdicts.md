# NLLB 2x2, Mistral-Nemo-Base-2407, seed 1 (scored on Narval; own_m and nllb_own_m trained on Rorqual, the other two on Narval)

## 51 trained languages, scoring nllbma (67166 prompts, 1317 problems)
| arm | ALL |
|---|---|
| base | 11.02 |
| own_m | 69.75 |
| nllb_own_m | 65.14 |
| translated_m | 58.92 |
| nllb_gold_m | 58.31 |

**L1** own_m - nllb_own_m +4.60 [+3.64, +5.58] (bar >= +0.5) and positive in 42/43 non-English own-routed languages (bar >= 35) -> HOLDS
**L2** nllb_own_m - nllb_gold_m +6.83 [+5.71, +7.98] (author, one translator)
**L3** translated_m - nllb_gold_m +0.60 [-0.29, +1.54] (translator, same human solutions)
own_m - translated_m +10.83 [+9.67, +12.02] (main comparison, matched rows)

mean over languages | all 50 | 43 own-routed | 7 rerouted | positive in (of 50) |
|---|---|---|---|---|
| L1 own_m - nllb_own_m | +4.53 | +5.81 | -3.32 | 45 |
| L2 nllb_own_m - nllb_gold_m | +6.85 | +7.04 | +5.63 | 50 |
| L3 translated_m - nllb_gold_m | +0.66 | +0.56 | +1.27 | 35 |
| main own_m - translated_m | +10.71 | +12.29 | +1.04 | 48 |
English: own_m 81.70, nllb_own_m 73.50, translated_m 65.22, nllb_gold_m 67.43
per-language own_m - nllb_own_m: am -16.6, sw -8.0, yi -6.8, cy -5.8, mn -1.4, or +0.5, ar +1.1, ml +1.7, eu +2.3, km +2.4, he +2.5, lo +3.1, ur +3.1, ne +3.6, pa +3.8, ky +3.9, uz +4.4, da +4.4, kk +4.9, gu +5.0, te +5.0, lt +5.1, ta +5.2, ka +5.3, es +5.5, tl +5.7, th +5.7, hy +6.2, kn +6.3, it +6.5, bn +6.7, fr +6.8, hi +6.8, sq +6.9, ko +7.0, pl +7.7, fa +7.7, ru +7.8, de +7.8, id +8.0, nl +8.0, el +8.0, cs +8.1, pt +8.1, tr +8.3, vi +9.0, hu +9.0, zh-cn +9.1, sk +9.8, ja +11.2
per-language nllb_own_m - nllb_gold_m: min +3.5, max +10.6

## 51 trained languages, scoring nllbmb (67166 prompts, 1317 problems)
| arm | ALL |
|---|---|
| base | 11.00 |
| own_m | 69.75 |
| nllb_own_m | 65.11 |
| translated_m | 59.01 |
| nllb_gold_m | 58.36 |

**L1** own_m - nllb_own_m +4.64 [+3.65, +5.60] (bar >= +0.5) and positive in 42/43 non-English own-routed languages (bar >= 35) -> HOLDS
**L2** nllb_own_m - nllb_gold_m +6.75 [+5.65, +7.87] (author, one translator)
**L3** translated_m - nllb_gold_m +0.65 [-0.27, +1.60] (translator, same human solutions)
own_m - translated_m +10.74 [+9.60, +11.92] (main comparison, matched rows)

mean over languages | all 50 | 43 own-routed | 7 rerouted | positive in (of 50) |
|---|---|---|---|---|
| L1 own_m - nllb_own_m | +4.57 | +5.91 | -3.62 | 45 |
| L2 nllb_own_m - nllb_gold_m | +6.76 | +6.87 | +6.12 | 50 |
| L3 translated_m - nllb_gold_m | +0.70 | +0.59 | +1.40 | 32 |
| main own_m - translated_m | +10.63 | +12.19 | +1.10 | 48 |
English: own_m 81.02, nllb_own_m 73.12, translated_m 65.15, nllb_gold_m 67.27

## 16 never-trained languages (21072 prompts): af az be bg bs ca gl hr mk ms no ro sl sr sv uk
| arm | ALL |
|---|---|
| base | 12.94 |
| own_m | 74.08 |
| nllb_own_m | 67.55 |
| translated_m | 60.40 |
| nllb_gold_m | 59.69 |

L1 own_m - nllb_own_m +6.53 [+5.20, +7.86]; positive in 16/16 languages
L2 nllb_own_m - nllb_gold_m +7.86 [+6.52, +9.28]; positive in 16/16 languages
L3 translated_m - nllb_gold_m +0.71 [-0.43, +1.91]; positive in 11/16 languages
main own_m - translated_m +13.68 [+12.24, +15.23]; positive in 16/16 languages
