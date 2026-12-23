# NLLB 2x2 on Narval, note written 2026-12-17 before any score of these arms was seen
The bars and comparisons of PREREG_floor50.md are unchanged. What differs is hardware only: A100 40 GB instead of H100, so the 32 examples
of each update are divided differently (4 GPUs x 2 x 4, Qwen 4 x 1 x 8, instead of 2 x 4 x 4), and scoring splits the model over 2 GPUs.
Mistral own_m and nllb_own_m (the two sides of L1) were both trained on Rorqual; Mistral translated_m and nllb_gold_m are trained on Narval,
so for Mistral L2 compares adapters from two clusters. All four arms of Qwen, and of Gemma, are trained on one cluster.
All arms compared with each other are scored in the same job.
