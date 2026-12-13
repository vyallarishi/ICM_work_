"""Stage 3 (seconds): pool the Qwen-written (stage 2, 37 languages) and Gemma-written (24 languages) results for each
student: is the native-vs-translated crossover more stable in chain-correctness units than in agreement units? Also
how agreement A and self-consistency S calibrate against chain correctness for each writer. Prints only.
The pooled self-consistency thresholds printed here (Qwen student 0.847, Mistral student 0.718) are the frozen
S thresholds of stages 4 and 5.

    python -m icm.experiments.q11_when_does_native_beat_translated.s3_gemma_writer.pooled_thresholds
"""
import json
import statistics as st

from ..common import CORE_RESULTS as R
from ..common import NVS as N
from ..common import sign_threshold as thr
from ..common import spearman as sp

agQ = json.load(open(N/'hypotheses/agreement.json'))['full66']; agG = json.load(open(N/'gemma/agreement_gemma.json'))
covQ = json.load(open(R/'arms_core24_coverage.json'))['own_unlabelled']; covF = json.load(open(N/'floor/runs/coverage.json'))['extension_own_coverage']
covG = json.load(open(N/'gemma/runs/coverage.json'))['coverage']
corrQ = {l: v['correct']/v['kept'] for l, v in covQ.items()}; corrQ.update({l: v['correct']/v['kept'] for l, v in covF.items()})
corrG = {l: v['own_correct']/v['own_kept'] for l, v in covG.items()}
for student in ['Qwen3-14B-Base', 'Mistral-Nemo-Base-2407']:
    fl = json.load(open(N/f'floor/results/floor_{student}_floor_s1.json'))['arms']
    gm = json.load(open(N/f'gemma/results/gemma_{student}_pipeline_s1.json'))['arms']
    Q = [(l, agQ[l]['A'], agQ[l]['S'], corrQ[l], (fl['own_unlabelled_s1']['accuracy'][l]-fl['translated_s1']['accuracy'][l])*100)
         for l in corrQ if l != 'en' and l in fl['own_unlabelled_s1']['accuracy']]
    G = [(l, agG[l]['A'], agG[l]['S'], corrG[l], (gm['gemma_own_unlabelled_s1']['accuracy'][l]-gm['translated_s1']['accuracy'][l])*100)
         for l in corrG if l != 'en']
    P = Q + G
    print(f'\n### student {student}: Qwen-gen n={len(Q)}, Gemma-gen n={len(G)}, pooled n={len(P)}')
    for name, idx in (('agreement A', 1), ('self-consistency S', 2), ('chain correctness', 3)):
        t, acc = thr([(p[idx], p[4]) for p in P]); tq, aq = thr([(p[idx], p[4]) for p in Q]); tg, ag_ = thr([(p[idx], p[4]) for p in G])
        print(f'  {name:20s} pooled Spearman {sp([p[idx] for p in P], [p[4] for p in P]):+.2f}; pooled threshold {t:.3f} (sign acc {acc:.2f}); '
              f'Qwen-gen threshold {tq:.3f} ({aq:.2f}); Gemma-gen threshold {tg:.3f} ({ag_:.2f})')
print('\n### calibration: agreement vs chain correctness per generator (mean A - mean correctness; Spearman)')
for name, pts in (('Qwen-gen', [(agQ[l]['A'], agQ[l]['S'], corrQ[l]) for l in corrQ if l != 'en']), ('Gemma-gen', [(agG[l]['A'], agG[l]['S'], corrG[l]) for l in corrG if l != 'en'])):
    print(f'  {name}: mean A {st.mean(p[0] for p in pts):.3f}, mean S {st.mean(p[1] for p in pts):.3f}, mean correct {st.mean(p[2] for p in pts):.3f}; '
          f'A-corr {st.mean(p[0]-p[2] for p in pts):+.3f}, S-corr {st.mean(p[1]-p[2] for p in pts):+.3f}; Spearman(A,corr) {sp([p[0] for p in pts],[p[2] for p in pts]):+.2f}, (S,corr) {sp([p[1] for p in pts],[p[2] for p in pts]):+.2f}')
