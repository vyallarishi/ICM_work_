"""Stage 1 (CPU, about a minute): per-language text statistics of the core-24 training arms: mean completion
length (chars), share of completions with calculator annotations '<<', and an English-leak rate (share of
completions where >= 8% of word tokens are common English function words). Read-only on the training files.
The English-leak rate of own_unlabelled is the predictor of H7. -> native_vs_sft/arm_text_stats.json

    python -m icm.experiments.q11_when_does_native_beat_translated.s1_core25.arm_text_stats
"""
import json
import re
from collections import defaultdict

from ..common import NVS, RUNS_CORE24

EN = set('the and of is to so that we are there then total each which has have will'.split())
W = re.compile(r"[^\W\d_]+", re.U)


def main():
    out = {}
    for arm in ['translated', 'own_unlabelled', 'gold_filtered']:
        s = defaultdict(lambda: [0, 0, 0, 0])
        for line in open(RUNS_CORE24 / f'sft_{arm}.jsonl', encoding='utf-8'):
            r = json.loads(line); c = r['completion']; w = [x.lower() for x in W.findall(c)]
            v = s[r['lang']]; v[0] += 1; v[1] += len(c); v[2] += '<<' in c
            v[3] += (sum(x in EN for x in w) / len(w) >= 0.08) if w else 0
        out[arm] = {l: dict(n=v[0], chars=v[1] / v[0], calc=v[2] / v[0], en_leak=v[3] / v[0]) for l, v in s.items()}
    langs = sorted(out['translated'])
    print(f'{"lang":6s} ' + ' | '.join(f'{a[:10]:>10s} chars calc% en%' for a in out))
    for l in langs:
        print(f'{l:6s} ' + ' | '.join(f'{out[a][l]["chars"]:16.0f} {out[a][l]["calc"]*100:4.0f} {out[a][l]["en_leak"]*100:3.0f}' for a in out))
    json.dump(out, open(NVS / 'arm_text_stats.json', 'w'), indent=1)


if __name__ == "__main__":
    main()
