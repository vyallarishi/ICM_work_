# Pilot, Mistral, seed 1: 7,470 problems, each used once (equal variety in every arm); 400 test problems x 67 languages
base: 11.21 (own job), 11.19 (nllb job)

| languages in training | A own_m | B nllb_own_m | C nllb_gold_m | D translated_m | A-B all 67 | A-B trained non-English, strong | A-B trained, weak | A-B never-trained 16 | B-C all 67 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 58.62 | 58.46 | 52.42 | 52.76 | +0.16 [-0.49, +0.79] | - | - | +0.72 [-0.48, +1.92] (16) | +6.04 [+4.86, +7.28] |
| 4 | 58.56 | 57.65 | 52.90 | 54.05 | +0.90 [-0.25, +2.02] | -0.25 [-2.83, +2.34] (3) | - | -0.16 [-2.00, +1.67] (16) | +4.75 [+3.44, +6.11] |
| 16 | 58.23 | 57.70 | 53.86 | 54.76 | +0.53 [-0.64, +1.60] | +0.02 [-1.65, +1.64] (13) | -2.62 [-6.25, +0.88] (2) | +1.00 [-0.69, +2.61] (16) | +3.84 [+2.53, +5.13] |
| 51 | 58.99 | 58.35 | 55.14 | 54.52 | +0.63 [-0.51, +1.76] | +1.08 [-0.17, +2.33] (43) | -1.07 [-3.11, +0.93] (7) | -0.14 [-1.81, +1.66] (16) | +3.21 [+1.80, +4.59] |

With 1 language (English) the A and B training files are identical, so that row's A-B is run-to-run noise.
At 51 languages, A-B positive in 26/43 strong trained languages; English +6.00

# Mistral cleaned rerun (v2), seed 1, 51 languages
## mainv2a: base 11.03, translated_s1 58.87, own_unlabelled_s1 71.97, routed_s1 72.57, v1_translated_s1 59.46, v1_own_unlabelled_s1 71.25, v1_routed_s1 71.75
v2: model-written - human +13.10 [+11.79, +14.33], positive in 49/50 languages; mixed - model-written +0.60 [+0.03, +1.17]; mixed - human +13.70 [+12.50, +14.92]; on the 7 weak languages mixed - model-written +7.57; per-language best 72.28
first round, rescored in the same job: model-written - human +11.79 [+10.49, +13.03], positive in 47/50 languages; mixed - model-written +0.50 [-0.00, +0.98]; mixed - human +12.29 [+11.09, +13.49]; on the 7 weak languages mixed - model-written +7.27; per-language best 71.57
## mainv2b: base 11.02, translated_s1 58.94, own_unlabelled_s1 71.91, routed_s1 72.59
v2: model-written - human +12.97 [+11.68, +14.20], positive in 49/50 languages; mixed - model-written +0.67 [+0.10, +1.23]; mixed - human +13.65 [+12.45, +14.84]; on the 7 weak languages mixed - model-written +7.42; per-language best 72.23
## MGSM (human-translated test set): base 16.06, translated_s1 57.92, own_unlabelled_s1 73.90, routed_s1 72.76, v1_translated_s1 59.09, v1_own_unlabelled_s1 73.02, v1_routed_s1 73.13
