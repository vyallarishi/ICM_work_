# Pilot: how many training languages are enough (written 2026-12-17, before any pilot training)

- **Student:** Mistral-Nemo-Base-2407, seed 1. Same recipe as the 51-language runs, max_len 2048.
- **Data:** 7,470 problems, each used once in every run. Only the number of languages changes: 1 (English), 4, 16, 51. Sets are nested, in one random order (seed 20261217, `data/pilot_info.json`), not chosen by hand and not redrawn.
- **Two sources:** model-written and human. A problem has the same language in both files.
- **Test:** 400 problems in each of 67 languages: the 51, and 16 that no run trains on.
- **Main reading:** mean accuracy on the 16 never-trained languages, and on the 35 that are trained only at 51.
- **Questions:** (1) Does English-only training already give the model-written advantage (model - human > 0 on the 16)? (2) Where does the curve flatten: the smallest k whose mean on the 16 is within 1 point of k = 51?
- **What follows:** flat from k = 4 or earlier: the full study covers 1, 2, 4 and 8 only. Otherwise it covers 1 to 51 with three random sets per size.
- **Limits:** one student, one seed, one draw of languages. At k > 1 the model-written data also contains more wrong answers in weak languages. No claim about a minimum number of languages is made from the pilot alone.

## Addendum 2026-12-17 (before any pilot training): run on Narval instead of Fir
All pilot trainings and the scoring run on Narval (A100 40 GB), so every comparison stays on one cluster. To fit in 40 GB, each GPU takes 2 examples x 8 accumulation steps (elsewhere 4 x 4): the same 32 examples per update. Scoring uses vLLM 0.25.0 (elsewhere 0.25.1). Pilot numbers are therefore not compared directly with the 51-language runs from other clusters. Data, questions and reading rules are unchanged.
