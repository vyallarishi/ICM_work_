# Last runs on Narval, note written 2026-12-20 before any of these scores was seen
1. Second seed of the NLLB 2x2 (Mistral, Qwen): the same four files, recipe, test items and bars as seed 1 (L1 = own_m - nllb_own_m >= +0.5
   and positive in >= 35 of 43 languages; L2, L3 and own_m - translated_m descriptive). Training seed 20261004 instead of 20261003: it changes the
   starting weights, the dropout and the example order, not the data. Scored once, not twice. Both seeds are reported whatever the outcome.
2. Qwen cleaned rerun (v2): own_unlabelled and routed are trained here on 4 A100; translated_v2 was trained on Rorqual on 2 H100. The first-round Qwen
   adapters are not on Narval, so they are not rescored in the same job (a departure from the addendum of 2026-12-12, point 3).
3. Restart files are written during training. They do not change the recipe.
