"""Stage 2 (seconds): the F-bars from results/floor_<student>_floor_<tag>.json (and MGSM). Read-only on the results.
The bars are in README.md; every bar prints HOLDS / FAILS.  -> floor/FLOOR_RESULTS_<tag>.md

    python -m icm.experiments.q11_when_does_native_beat_translated.s2_floor38.score [tag, default s1]
"""
import json
import math
import statistics as st
import sys

from ..common import BAND, BELOW, FLOOR, HYP, Report, language_selection, out_dir, web_share
from ..common import spearman as sp

N = FLOOR
TAG = sys.argv[1] if len(sys.argv) > 1 else "s1"
cov = json.load(open(N / "runs/coverage.json"))
A, route = cov["A"], cov["route"]
ag = json.load(open(HYP / "agreement.json"))["full66"]
WEB = web_share(language_selection())
CORE_HI = [l for l in route if l not in BELOW + BAND and l != "en" and A[l] >= 0.90]
say = Report()

verdict = {}
say(f"# Floor experiment results (tag {TAG})\n")
for student in ("Qwen3-14B-Base", "Mistral-Nemo-Base-2407"):
    f = N / f"results/floor_{student}_floor_{TAG}.json"
    if not f.exists():
        say(f"## {student}: no result file yet ({f.name})\n"); continue
    arms = json.load(open(f))["arms"]
    acc = {a.rsplit("_s", 1)[0]: {l: v * 100 for l, v in arms[a]["accuracy"].items()} for a in arms if a != "base"}
    T, O, R = acc["translated"], acc["own_unlabelled"], acc["routed"]
    gain = {l: O[l] - T[l] for l in route if l in O}
    say(f"## {student}\n")
    say("| arm | ALL | core | below | band |"); say("|---|---|---|---|---|")
    for name, a in (("translated", T), ("own_unlabelled", O), ("routed", R)):
        say(f"| {name} | {a['ALL']:.2f} | {st.mean(a[l] for l in route if l not in BELOW + BAND):.2f} | {st.mean(a[l] for l in BELOW):.2f} | {st.mean(a[l] for l in BAND):.2f} |")
    say("\nper-language own − translated (A):")
    say(", ".join(f"{l} {gain[l]:+.1f} ({A[l]:.2f})" for l in sorted(gain, key=A.get)))
    f1 = sum(gain[l] < 0 for l in BELOW); verdict[f"F1/{student}"] = f1 >= 4
    say(f"\n**F1** below-floor negatives: {f1}/5 → {'HOLDS' if f1 >= 4 else 'FAILS'}")
    f2n = sum(gain[l] >= 0 for l in BAND); band_mean, hi_mean = st.mean(gain[l] for l in BAND), st.mean(gain[l] for l in CORE_HI)
    verdict[f"F2/{student}"] = f2n >= 5 and band_mean < hi_mean
    say(f"**F2** band non-negative: {f2n}/8; band mean {band_mean:+.2f} vs core(A≥0.90) mean {hi_mean:+.2f} → {'HOLDS' if verdict[f'F2/{student}'] else 'FAILS'}")
    L = [l for l in gain if l != "en"]; rho = sp([gain[l] for l in L], [A[l] for l in L]); verdict[f"F3/{student}"] = rho >= 0.5
    say(f"**F3** Spearman(gain, A) over {len(L)} languages: {rho:+.2f} → {'HOLDS' if rho >= 0.5 else 'FAILS'}")
    tr = [l for l in route if route[l] == "translated"]; ow = [l for l in route if route[l] == "own_unlabelled"]
    d_own, d_tr = R["ALL"] - O["ALL"], R["ALL"] - T["ALL"]
    m_tr = st.mean(R[l] - O[l] for l in tr); m_ow = st.mean(R[l] - O[l] for l in ow)
    verdict[f"F4/{student}"] = d_own >= 0.5 and d_tr >= 0.5 and m_tr >= 2.0 and abs(m_ow) <= 1.0
    say(f"**F4** routed − own {d_own:+.2f}, routed − translated {d_tr:+.2f}; in the 7 rerouted languages routed − own {m_tr:+.2f}; "
        f"in the 31 own-routed |routed − own| {abs(m_ow):.2f} → {'HOLDS' if verdict[f'F4/{student}'] else 'FAILS'}")
    S = {l: ag[l]["S"] for l in L}; W = {l: math.log10(WEB[l]) for l in L if l in WEB}
    say(f"**F5a** Spearman(gain, S) {sp([gain[l] for l in L], [S[l] for l in L]):+.2f}; Spearman(gain, log web) "
        f"{sp([gain[l] for l in W], [W[l] for l in W]):+.2f}")
    g = N / f"results/floor_{student}_mgsm_human_{TAG}.json"
    if g.exists():
        ma = json.load(open(g))["arms"]
        say("**F5d** MGSM human ALL: " + ", ".join(f"{a} {ma[a]['accuracy']['ALL'] * 100:.2f}" for a in ma))
    say()
say("## Verdicts\n" + "\n".join(f"- {k}: {'HOLDS' if v else 'FAILS'}" for k, v in verdict.items()))
say.write(out_dir(N) / f"FLOOR_RESULTS_{TAG}.md")
