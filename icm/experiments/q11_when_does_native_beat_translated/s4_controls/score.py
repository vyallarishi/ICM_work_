"""Stage 4 (seconds): the routing controls for the Qwen and Mistral students (bars R1a-c) and the third student,
Gemma (bar R3), seed 1, with paired problem-clustered bootstrap CIs. Read-only on the results. The bars are in
README.md; every bar prints HOLDS / FAILS.  -> fir_round3/CONTROLS_RESULTS_s1.md

    python -m icm.experiments.q11_when_does_native_beat_translated.s4_controls.score
"""
import json
import statistics as st

import numpy as np

from ..common import BAND, BELOW
from ..common import CONTROLS as H
from ..common import NVS as N
from ..common import Report, ci_text, out_dir
from ..common import spearman as sp

rng = np.random.default_rng(0); B = 2000
cov = json.load(open(N / "floor/runs/coverage.json")); A, route = cov["A"], cov["route"]
S = {l: v["S"] for l, v in json.load(open(N / "hypotheses/agreement.json"))["full66"].items()}
REROUTED = [l for l in route if route[l] == "translated"]
PREV = {"Qwen3-14B-Base": {"translated": 77.31, "own_unlabelled": 79.37, "routed": 81.50},   # the stage-2 evaluation of the same adapters
        "Mistral-Nemo-Base-2407": {"translated": 60.34, "own_unlabelled": 68.88, "routed": 69.87}}
say = Report()


def load(res, ev):
    d = json.load(open(res)); rows = [json.loads(l) for l in open(ev, encoding="utf-8")]
    assert len(rows) == d["n_prompts"]
    pid = np.array([int(r["id"].rsplit("_", 1)[1]) for r in rows])
    arms = {k.rsplit("_s", 1)[0] if k != "base" else k: v for k, v in d["arms"].items()}
    return arms, pid
def ci(a, b, pid):
    return ci_text(a, b, pid, rng, B)
def groups(acc):
    core = [l for l in route if l not in BELOW + BAND]
    return f"{acc['ALL']:.2f} | {st.mean(acc[l] for l in core):.2f} | {st.mean(acc[l] for l in BELOW):.2f} | {st.mean(acc[l] for l in BAND):.2f}"

verdict = {}
say("# Stage R results (seed 1, Rorqual, 38-language floor set)\n")
say("Bars: `PREREG_round3.md` R1a-c (controls) and R3 (third student). Evaluations re-scored the seed-1 translated / own /")
say("routed adapters in the same job as the new arms, so every comparison is within one evaluation.\n")
for stu in ("Qwen3-14B-Base", "Mistral-Nemo-Base-2407"):
    arms, pid = load(H / f"results/ctrl_{stu}_floor_s1.json", N / "floor/runs/eval_floor.jsonl")
    acc = {k: {l: 100 * x for l, x in v["accuracy"].items()} for k, v in arms.items()}
    C = {k: np.array(v["correct"], dtype=float) for k, v in arms.items()}
    orc = f"oracle_{stu}"
    say(f"## {stu}\n"); say("| arm | ALL | core | below | band |"); say("|---|---|---|---|---|")
    for k in ("base", "translated", "own_unlabelled", "routed", "random_mix", "union", orc):
        say(f"| {k} | {groups(acc[k])} |")
    say("\nRe-evaluation check (same adapters, Oct 24 vs now, ALL): " + ", ".join(f"{k} {PREV[stu][k]:.2f} → {acc[k]['ALL']:.2f}" for k in PREV[stu]))
    d = {"R1a routed − random_mix": ("routed", "random_mix", lambda x: x >= 0.5, "≥ +0.5"),
         "R1b routed − union": ("routed", "union", lambda x: x >= -0.5, "≥ −0.5"),
         "R1c oracle − routed": (orc, "routed", lambda x: x <= 1.0, "≤ +1.0")}
    say("\n| bar | diff [95% CI] | bar | verdict |"); say("|---|---|---|---|")
    for name, (a, b, test, bar) in d.items():
        diff = acc[a]["ALL"] - acc[b]["ALL"]; ok = test(diff); verdict[f"{name.split()[0]}/{stu}"] = ok
        say(f"| {name} | {ci(C[a], C[b], pid)} | {bar} | {'HOLDS' if ok else 'FAILS'} |")
    say(f"| routed − translated | {ci(C['routed'], C['translated'], pid)} | | |")
    say(f"| random_mix − translated | {ci(C['random_mix'], C['translated'], pid)} | | |")
    say(f"| union − own_unlabelled | {ci(C['union'], C['own_unlabelled'], pid)} | | |")
    say(f"\nWhere the oracle differs from the rule: oracle picks translated in {sum(1 for l in route if acc['translated'][l] > acc['own_unlabelled'][l])} languages "
        f"(rule: {len(REROUTED)}); in the 7 rerouted languages random_mix − own = {st.mean(acc['random_mix'][l] - acc['own_unlabelled'][l] for l in REROUTED):+.2f}, "
        f"routed − own = {st.mean(acc['routed'][l] - acc['own_unlabelled'][l] for l in REROUTED):+.2f}")
    g = json.load(open(H / f"results/ctrl_{stu}_mgsm_human_s1.json"))["arms"]
    say("MGSM human ALL: " + ", ".join(f"{k} {v['accuracy']['ALL'] * 100:.2f}" for k, v in g.items()) + "\n")

stu = "gemma-3-12b-pt-text"
arms, pid = load(H / f"results/floor_{stu}_floor_s1.json", N / "floor/runs/eval_floor.jsonl")
acc = {k: {l: 100 * x for l, x in v["accuracy"].items()} for k, v in arms.items()}
C = {k: np.array(v["correct"], dtype=float) for k, v in arms.items()}
T, O, R = acc["translated"], acc["own_unlabelled"], acc["routed"]
gain = {l: O[l] - T[l] for l in route}
say(f"## {stu} (third student)\n"); say("| arm | ALL | core | below | band |"); say("|---|---|---|---|---|")
for k in ("base", "translated", "own_unlabelled", "routed", "random_mix"):
    say(f"| {k} | {groups(acc[k])} |")
say("\nper-language own − translated (A):")
say(", ".join(f"{l} {gain[l]:+.1f} ({A[l]:.2f})" for l in sorted(gain, key=A.get)))
L = [l for l in route if l != "en"]
rho_s = sp([gain[l] for l in L], [S[l] for l in L]); rho_a = sp([gain[l] for l in L], [A[l] for l in L])
d_best = R["ALL"] - max(O["ALL"], T["ALL"]); r3 = rho_s >= 0.5 and d_best >= 0.5; verdict[f"R3/{stu}"] = r3
say(f"\n**R3** Spearman(gain, S) over 37 languages {rho_s:+.2f} (A: {rho_a:+.2f}); routed − max(own, translated) {d_best:+.2f} → {'HOLDS' if r3 else 'FAILS'}")
say(f"below-floor negatives: {sum(gain[l] < 0 for l in BELOW)}/5; native wins in {sum(gain[l] > 0 for l in L)}/37; "
    f"sign agreement with the frozen A-rule: {sum((gain[l] > 0) == (route[l] == 'own_unlabelled') for l in L)}/37")
say("\n| comparison | diff [95% CI] |"); say("|---|---|")
for a, b in (("own_unlabelled", "translated"), ("routed", "own_unlabelled"), ("routed", "translated"), ("routed", "random_mix"), ("random_mix", "translated")):
    say(f"| {a} − {b} | {ci(C[a], C[b], pid)} |")
say(f"\nin the 7 rerouted languages routed − own = {st.mean(R[l] - O[l] for l in REROUTED):+.2f}; in the 31 own-routed |routed − own| = {abs(st.mean(R[l] - O[l] for l in route if route[l] == 'own_unlabelled')):.2f}")
g = json.load(open(H / f"results/floor_{stu}_mgsm_human_s1.json"))["arms"]
say("MGSM human ALL: " + ", ".join(f"{k} {v['accuracy']['ALL'] * 100:.2f}" for k, v in g.items()))
say("\n## Verdicts\n" + "\n".join(f"- {k}: {'HOLDS' if v else 'FAILS'}" for k, v in verdict.items()))
say("- R1d (S-routed): not run (INCLUDE_S was off)")
say.write(out_dir(H) / "CONTROLS_RESULTS_s1.md")
