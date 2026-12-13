"""Stages 1-3 (seconds): paired, problem-clustered bootstrap 95% CIs for the arm differences, from the per-item
'correct' lists that evaluate.py stores in every result file (same order as the test file). Clusters = GSM8K
problem id, so the same problem in all languages is resampled together. 2,000 resamples, one generator for the
whole report (so the numbers depend on the order of the comparisons).  -> analysis/ci_bootstrap.md

    python -m icm.experiments.q11_when_does_native_beat_translated.s3_gemma_writer.bootstrap_cis
"""
import json

import numpy as np

from ..common import CORE as F
from ..common import NVS as N
from ..common import Report, cluster_ci, out_dir

rng = np.random.default_rng(0); B = 2000
say = Report()
# result-file tags of the stage-1 evaluations: translated is in `gold`, the own-chain arms in the second tag
STAGE1_TAGS = (('Qwen3-14B-Base', 'wave2'), ('Mistral-Nemo-Base-2407', 'wave2a'))


def load(res, ev):
    d = json.load(open(res)); rows = [json.loads(l) for l in open(ev, encoding='utf-8')]
    assert len(rows) == d['n_prompts'], (res, len(rows), d['n_prompts'])
    pid = np.array([int(r['id'].rsplit('_', 1)[1]) for r in rows]); lang = np.array([r['lang'] for r in rows])
    arms = {k: np.array(v['correct'], dtype=float) for k, v in d['arms'].items()}
    return arms, pid, lang


def ci(a, b, pid, mask=None):
    return cluster_ci(a, b, pid, rng, B, mask)


def seedmean(arms, name):
    ks = [k for k in arms if k.rsplit('_s', 1)[0] == name]; return np.mean([arms[k] for k in ks], axis=0) if ks else None
say('# Paired problem-clustered bootstrap CIs (95%, 2,000 resamples)\n')
say('## Experiment A: core-24 (seed means where 2 seeds)\n'); say('| student | comparison | test | diff [CI] |'); say('|---|---|---|---|')
for st, tag in STAGE1_TAGS:
    for tset in ('pipeline', 'mgsm_human', 'heldout'):
        ev = F / f'runs_core24/eval_{tset}.jsonl'
        a1, p1, _ = load(F / f'results/core24_{st}_{tset}_gold.json', ev); a2, p2, _ = load(F / f'results/core24_{st}_{tset}_{tag}.json', ev)
        T, O, G = seedmean(a1, 'translated'), seedmean(a2, 'own_unlabelled'), seedmean(a2, 'gold_filtered')
        for name, x, y in (('own − translated', O, T), ('gold − own', G, O)):
            m, lo, hi = ci(x, y, p1); say(f'| {st[:7]} | {name} | {tset} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] |')
say('\n## Floor experiment (seed 1; 38 languages)\n'); say('| student | comparison | group | diff [CI] |'); say('|---|---|---|---|')
BELOW = {'am', 'mn', 'cy', 'km', 'ky'}; RER = BELOW | {'sw', 'eu'}
for st in ('Qwen3-14B-Base', 'Mistral-Nemo-Base-2407'):
    arms, pid, lang = load(N / f'floor/results/floor_{st}_floor_s1.json', N / 'floor/runs/eval_floor.jsonl')
    T, O, R = arms['translated_s1'], arms['own_unlabelled_s1'], arms['routed_s1']
    for name, x, y in (('own − translated', O, T), ('routed − own', R, O), ('routed − translated', R, T)):
        for g, mask in (('ALL', None), ('below floor (5)', np.isin(lang, list(BELOW))), ('rerouted (7)', np.isin(lang, list(RER))), ('own-routed (31)', ~np.isin(lang, list(RER)))):
            m, lo, hi = ci(x, y, pid, mask); say(f'| {st[:7]} | {name} | {g} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] |')
say('\n## Gemma-generator experiment (seed 1; core 25)\n'); say('| student | comparison | diff [CI] |'); say('|---|---|---|')
for st in ('Qwen3-14B-Base', 'Mistral-Nemo-Base-2407'):
    arms, pid, lang = load(N / f'gemma/results/gemma_{st}_pipeline_s1.json', F / 'runs_core24/eval_pipeline.jsonl')
    T, O, G, R = arms['translated_s1'], arms['gemma_own_unlabelled_s1'], arms['gemma_gold_filtered_s1'], arms['gemma_routed_s1']
    for name, x, y in (('gemma_own − translated', O, T), ('gemma_gold − translated', G, T), ('gemma_gold − gemma_own', G, O), ('gemma_routed − translated', R, T)):
        m, lo, hi = ci(x, y, pid); say(f'| {st[:7]} | {name} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] |')
say.write(out_dir(N / 'analysis') / 'ci_bootstrap.md')
