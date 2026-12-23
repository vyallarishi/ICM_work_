# 50-language round, seed 1 (Rorqual)

Languages: 51 (50 + English); new: pt it nl pl cs ar fa he hi el ta ne ur; translated-routed by the A-rule: am cy eu km ky mn sw.
Bars: `PREREG_floor50.md`. Every comparison below is within one evaluation job.

## Qwen3-14B-Base

| arm | ALL | core | below | band | new |
|---|---|---|---|---|---|
| base | 59.60 | 59.91 | 43.14 | 60.08 | 65.06 |
| translated | 76.91 | 77.56 | 72.02 | 76.21 | 77.99 |
| own_unlabelled | 80.87 | 83.27 | 62.64 | 77.04 | 85.62 |
| routed | 82.35 | 84.36 | 73.28 | 77.04 | 85.22 |

per-language own − translated (A), new languages in bold:
am -28.9 (0.49), sw -11.8 (0.72), mn -6.2 (0.76), cy -7.7 (0.76), km -3.5 (0.79), eu -3.0 (0.79), ky -0.5 (0.82), yi -1.5 (0.83), ka -0.5 (0.85), lo -2.4 (0.85), uz +5.4 (0.87), or -0.5 (0.87), ml -0.6 (0.89), kk +6.0 (0.89), gu +3.0 (0.89), hy +3.3 (0.90), pa +3.1 (0.90), **ne +5.8** (0.90), kn +1.8 (0.90), te +1.4 (0.90), **ta +4.9** (0.91), **ur +3.9** (0.92), **he +6.3** (0.92), sq +8.6 (0.92), tl +4.2 (0.92), tr +6.8 (0.93), th +4.5 (0.93), hu +6.8 (0.93), lt +5.7 (0.93), ko +6.8 (0.93), bn +9.0 (0.93), ja +7.4 (0.93), **hi +8.3** (0.94), **ar +3.3** (0.94), da +2.6 (0.94), **fa +8.8** (0.94), vi +8.7 (0.95), **el +9.3** (0.95), sk +8.0 (0.95), **pl +9.6** (0.95), fr +9.2 (0.95), zh-cn +6.8 (0.95), **cs +9.3** (0.95), de +9.1 (0.95), ru +9.9 (0.95), **nl +9.5** (0.96), **it +9.9** (0.96), id +11.6 (0.96), es +10.6 (0.96), **pt +10.3** (0.96), en +9.7 (0.97)

**N1** native wins in 13/13 new languages (bar ≥ 11) → HOLDS
**N2** Spearman(gain, A) over 50 = +0.92 (S: +0.89; bar ≥ 0.5) → HOLDS
**F4** routed − own +1.48 [+1.21, +1.75], routed − translated +5.43 [+4.48, +6.31]; rerouted 7: routed − own = +10.93 (≥ +2.0); own-routed 44: -0.03 (|·| ≤ 1.0) → HOLDS
own − translated overall +3.96 [+3.02, +4.91]; below-floor negatives 5/5; native wins 38/50; sign agreement with the A-rule 45/50

**C1** 38-set languages, 51-language training minus 38-language training (mean over the 38): translated -0.79, own_unlabelled -0.13, routed -0.13

**R1c** oracle − routed +0.29 [+0.02, +0.57] (bar ≤ +1.0) → HOLDS; oracle picks translated in 12 languages: am cy eu ka km ky lo ml mn or sw yi

## Mistral-Nemo-Base-2407

| arm | ALL | core | below | band | new |
|---|---|---|---|---|---|
| base | 11.02 | 12.17 | 5.89 | 7.80 | 12.75 |
| translated | 59.50 | 61.27 | 50.85 | 55.43 | 61.95 |
| own_unlabelled | 71.11 | 74.82 | 51.05 | 63.40 | 76.44 |
| routed | 71.78 | 75.23 | 58.46 | 62.61 | 75.91 |

per-language own − translated (A), new languages in bold:
am -14.9 (0.49), sw -1.3 (0.72), mn +1.8 (0.76), cy +3.3 (0.76), km +3.1 (0.79), eu +5.1 (0.79), ky +7.7 (0.82), yi +7.6 (0.83), ka +10.5 (0.85), lo +1.1 (0.85), uz +11.7 (0.87), or +1.8 (0.87), ml +9.0 (0.89), kk +10.0 (0.89), gu +11.5 (0.89), hy +11.2 (0.90), pa +12.4 (0.90), **ne +10.9** (0.90), kn +7.4 (0.90), te +9.9 (0.90), **ta +12.2** (0.91), **ur +10.9** (0.92), **he +10.2** (0.92), sq +16.1 (0.92), tl +15.6 (0.92), tr +14.0 (0.93), th +13.6 (0.93), hu +14.7 (0.93), lt +15.8 (0.93), ko +15.0 (0.93), bn +13.1 (0.93), ja +15.7 (0.93), **hi +12.8** (0.94), **ar +10.9** (0.94), da +11.8 (0.94), **fa +17.0** (0.94), vi +16.8 (0.95), **el +19.2** (0.95), sk +15.9 (0.95), **pl +17.2** (0.95), fr +15.4 (0.95), zh-cn +16.2 (0.95), **cs +16.0** (0.95), de +15.3 (0.95), ru +16.9 (0.95), **nl +17.3** (0.96), **it +15.9** (0.96), id +20.4 (0.96), es +15.8 (0.96), **pt +17.9** (0.96), en +16.9 (0.97)

**N1** native wins in 13/13 new languages (bar ≥ 11) → HOLDS
**N2** Spearman(gain, A) over 50 = +0.89 (S: +0.88; bar ≥ 0.5) → HOLDS
**F4** routed − own +0.67 [+0.17, +1.16], routed − translated +12.28 [+11.04, +13.51]; rerouted 7: routed − own = +7.45 (≥ +2.0); own-routed 44: -0.41 (|·| ≤ 1.0) → HOLDS
own − translated overall +11.61 [+10.39, +12.84]; below-floor negatives 1/5; native wins 48/50; sign agreement with the A-rule 45/50

**C1** 38-set languages, 51-language training minus 38-language training (mean over the 38): translated -1.80, own_unlabelled +0.43, routed +0.48

**R1c** oracle − routed -0.13 [-0.66, +0.41] (bar ≤ +1.0) → HOLDS; oracle picks translated in 2 languages: am sw

## gemma-3-12b-pt-text

| arm | ALL | core | below | band | new |
|---|---|---|---|---|---|
| base | 24.55 | 24.99 | 19.43 | 24.63 | 25.60 |
| translated | 66.93 | 67.54 | 64.16 | 65.61 | 67.62 |
| own_unlabelled | 76.92 | 79.57 | 60.01 | 73.46 | 80.46 |
| routed | 78.72 | 80.41 | 73.97 | 73.53 | 80.49 |

per-language own − translated (A), new languages in bold:
am -25.1 (0.49), sw -6.7 (0.72), mn -1.8 (0.76), cy -4.7 (0.76), km +4.3 (0.79), eu +2.8 (0.79), ky +6.6 (0.82), yi +5.2 (0.83), ka +6.8 (0.85), lo +5.9 (0.85), uz +10.6 (0.87), or +8.6 (0.87), ml +7.6 (0.89), kk +8.5 (0.89), gu +10.6 (0.89), hy +8.4 (0.90), pa +9.6 (0.90), **ne +8.0** (0.90), kn +9.9 (0.90), te +8.2 (0.90), **ta +9.0** (0.91), **ur +7.7** (0.92), **he +10.8** (0.92), sq +13.5 (0.92), tl +12.8 (0.92), tr +12.9 (0.93), th +12.1 (0.93), hu +15.8 (0.93), lt +11.9 (0.93), ko +12.2 (0.93), bn +11.4 (0.93), ja +15.3 (0.93), **hi +11.7** (0.94), **ar +9.6** (0.94), da +13.6 (0.94), **fa +16.5** (0.94), vi +13.7 (0.95), **el +15.6** (0.95), sk +14.6 (0.95), **pl +14.0** (0.95), fr +14.3 (0.95), zh-cn +14.4 (0.95), **cs +15.0** (0.95), de +14.1 (0.95), ru +15.0 (0.95), **nl +16.0** (0.96), **it +15.3** (0.96), id +16.9 (0.96), es +16.1 (0.96), **pt +17.7** (0.96), en +16.9 (0.97)

**N1** native wins in 13/13 new languages (bar ≥ 11) → HOLDS
**N2** Spearman(gain, A) over 50 = +0.92 (S: +0.91; bar ≥ 0.5) → HOLDS
**F4** routed − own +1.80 [+1.41, +2.20], routed − translated +11.79 [+10.61, +12.94]; rerouted 7: routed − own = +13.52 (≥ +2.0); own-routed 44: -0.07 (|·| ≤ 1.0) → HOLDS
own − translated overall +9.99 [+8.79, +11.20]; below-floor negatives 3/5; native wins 46/50; sign agreement with the A-rule 47/50

**C1** 38-set languages, 51-language training minus 38-language training (mean over the 38): translated -0.68, own_unlabelled -0.09, routed +0.22

**R1c** oracle − routed -0.55 [-0.97, -0.13] (bar ≤ +1.0) → HOLDS; oracle picks translated in 4 languages: am cy mn sw

NLLB quality gate (own): kept 300082/373650 rows (80.3%), per-language 40.7-94.6%; failures {'numbers_differ': 33930, 'calc_lost': 34455, 'degenerate': 4944, 'placeholder_left': 122, 'copied_english': 1, 'length': 22, 'wrong_script': 94}; UNDER 50%: ja 40.7%, ne 49.1%
NLLB quality gate (gold): kept 312382/373650 rows (83.6%), per-language 46.4-95.5%; failures {'calc_lost': 40129, 'numbers_differ': 17115, 'degenerate': 3637, 'wrong_script': 232, 'placeholder_left': 79, 'copied_english': 37, 'length': 39}; UNDER 50%: ja 46.4%
NLLB translation (own, 50 languages): gate passed in pass 1 61.5%, pass 2 +11.8%, sentence mix +7.0%; 28.5 solutions/s
NLLB translation (gold, 50 languages): gate passed in pass 1 65.9%, pass 2 +11.5%, sentence mix +6.3%; 43.6 solutions/s

## Verdicts
- N1/Qwen3-14B-Base: HOLDS
- N2/Qwen3-14B-Base: HOLDS
- F4/Qwen3-14B-Base: HOLDS
- R1c/Qwen3-14B-Base: HOLDS
- N1/Mistral-Nemo-Base-2407: HOLDS
- N2/Mistral-Nemo-Base-2407: HOLDS
- F4/Mistral-Nemo-Base-2407: HOLDS
- R1c/Mistral-Nemo-Base-2407: HOLDS
- N1/gemma-3-12b-pt-text: HOLDS
- N2/gemma-3-12b-pt-text: HOLDS
- F4/gemma-3-12b-pt-text: HOLDS
- R1c/gemma-3-12b-pt-text: HOLDS
