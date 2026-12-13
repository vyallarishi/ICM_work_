"""Stage 5 (seconds): the 51-language bars (N1, N2, F4, R1a-d, L1-L3, C1) from
results/floor50_<student>_{main,ctrl,nllb,oracle,mgsm_human}_s1.json, with paired problem-clustered bootstrap CIs.
Read-only on the results; skips files that do not exist yet. The bars are in README.md; every bar prints HOLDS / FAILS.
-> <floor50>/FLOOR50_RESULTS_s1.md

MAIN=<tag> scores another main evaluation (results/floor50_<student>_<tag>_s1.json), for example the second run
MAIN=main_rep2, into FLOOR50_RESULTS_<tag>_s1.md.

    python -m icm.experiments.q11_when_does_native_beat_translated.s5_floor51.score
"""
import json
import os
import statistics as st

import numpy as np

from ..common import BAND, BELOW, CONTROLS, RUNS_CORE24, Report, ci_text, out_dir
from ..common import FLOOR50 as H
from ..common import spearman as sp

rng = np.random.default_rng(0); B = 2000
MAIN = os.environ.get("MAIN", "main")
cov = json.load(open(H / "runs/coverage50.json")); A, S, route, NEW = cov["A"], cov["S"], cov["route"], cov["new"]
LANGS = cov["languages"]; L = [l for l in LANGS if l != "en"]; RER = cov["rerouted"]; OWN_ROUTED = [l for l in LANGS if route[l] == "own_unlabelled"]
STUDENTS = ["Qwen3-14B-Base", "Mistral-Nemo-Base-2407", "gemma-3-12b-pt-text"]
verdict = {}
say = Report()
def load(path):
    d = json.load(open(path)); rows = [json.loads(l) for l in open(H / "runs/eval_floor50.jsonl", encoding="utf-8")]
    if d["n_prompts"] != len(rows):   # MGSM file
        rows = [json.loads(l) for l in open(RUNS_CORE24 / "eval_mgsm_human.jsonl", encoding="utf-8")]
    assert d["n_prompts"] == len(rows), (path, d["n_prompts"], len(rows))
    pid = np.array([int(r["id"].rsplit("_", 1)[1]) for r in rows])
    arms = {(k.rsplit("_s", 1)[0] if k != "base" else k): v for k, v in d["arms"].items()}
    acc = {k: {l: 100 * x for l, x in v["accuracy"].items()} for k, v in arms.items()}
    C = {k: np.array(v["correct"], dtype=float) for k, v in arms.items()}
    return acc, C, pid
def ci(a, b, pid):
    return ci_text(a, b, pid, rng, B)
def groups(acc):
    core = [l for l in LANGS if l not in BELOW + BAND + NEW]
    g = lambda ls: f"{st.mean(acc[l] for l in ls):.2f}"
    return f"{acc['ALL']:.2f} | {g(core)} | {g(BELOW)} | {g(BAND)} | {g(NEW)}"
def bar(name, stu, ok): verdict[f"{name}/{stu}"] = ok; return "HOLDS" if ok else "FAILS"

say("# 50-language round, seed 1 (Rorqual)\n")
say(f"Languages: {len(LANGS)} (50 + English); new: {' '.join(NEW)}; translated-routed by the A-rule: {' '.join(RER)}.")
say("Bars: `PREREG_floor50.md`. Every comparison below is within one evaluation job.\n")
for stu in STUDENTS:
    say(f"## {stu}\n")
    f = H / f"results/floor50_{stu}_{MAIN}_s1.json"
    if not f.exists(): say("main evaluation not finished\n"); continue
    acc, C, pid = load(f); T, O, R = acc["translated"], acc["own_unlabelled"], acc["routed"]
    gain = {l: O[l] - T[l] for l in LANGS}
    say("| arm | ALL | core | below | band | new |"); say("|---|---|---|---|---|---|")
    for k in ("base", "translated", "own_unlabelled", "routed"): say(f"| {k} | {groups(acc[k])} |")
    say("\nper-language own − translated (A), new languages in bold:")
    say(", ".join((f"**{l} {gain[l]:+.1f}**" if l in NEW else f"{l} {gain[l]:+.1f}") + f" ({A[l]:.2f})" for l in sorted(LANGS, key=A.get)))
    n1 = sum(gain[l] > 0 for l in NEW); rho = sp([gain[l] for l in L], [A[l] for l in L]); rho_s = sp([gain[l] for l in L], [S[l] for l in L])
    say(f"\n**N1** native wins in {n1}/13 new languages (bar ≥ 11) → {bar('N1', stu, n1 >= 11)}")
    say(f"**N2** Spearman(gain, A) over 50 = {rho:+.2f} (S: {rho_s:+.2f}; bar ≥ 0.5) → {bar('N2', stu, rho >= 0.5)}")
    d_own, d_tr = R["ALL"] - O["ALL"], R["ALL"] - T["ALL"]
    m_rer = st.mean(R[l] - O[l] for l in RER); m_own = st.mean(R[l] - O[l] for l in OWN_ROUTED)
    f4 = d_own >= 0.5 and d_tr >= 0.5 and m_rer >= 2.0 and abs(m_own) <= 1.0
    say(f"**F4** routed − own {ci(C['routed'], C['own_unlabelled'], pid)}, routed − translated {ci(C['routed'], C['translated'], pid)}; "
        f"rerouted 7: routed − own = {m_rer:+.2f} (≥ +2.0); own-routed 44: {m_own:+.2f} (|·| ≤ 1.0) → {bar('F4', stu, f4)}")
    say(f"own − translated overall {ci(C['own_unlabelled'], C['translated'], pid)}; below-floor negatives {sum(gain[l] < 0 for l in BELOW)}/5; native wins {sum(gain[l] > 0 for l in L)}/50; "
        f"sign agreement with the A-rule {sum((gain[l] > 0) == (route[l] == 'own_unlabelled') for l in L)}/50")
    # C1: the 38-set languages under 51-language training vs the 38-language training of stages 2 and 4
    old = {"Qwen3-14B-Base": CONTROLS / "results/ctrl_Qwen3-14B-Base_floor_s1.json", "Mistral-Nemo-Base-2407": CONTROLS / "results/ctrl_Mistral-Nemo-Base-2407_floor_s1.json",
           "gemma-3-12b-pt-text": CONTROLS / "results/floor_gemma-3-12b-pt-text_floor_s1.json"}[stu]
    if old.exists():
        o38 = json.load(open(old))["arms"]; l38 = [l for l in LANGS if l not in NEW]
        say("\n**C1** 38-set languages, 51-language training minus 38-language training (mean over the 38): " +
            ", ".join(f"{k} {st.mean(acc[k][l] - 100 * o38[k + '_s1']['accuracy'][l] for l in l38):+.2f}" for k in ("translated", "own_unlabelled", "routed")))
    f = H / f"results/floor50_{stu}_ctrl_s1.json"
    if f.exists():
        acc2, C2, pid2 = load(f); sr = f"s_routed_{stu}"
        say("\n| controls (within one evaluation) | ALL | diff vs routed [95% CI] | bar | verdict |"); say("|---|---|---|---|---|")
        say(f"| routed | {acc2['routed']['ALL']:.2f} | | | |")
        d = acc2["routed"]["ALL"] - acc2["random_mix"]["ALL"]; say(f"| random_mix | {acc2['random_mix']['ALL']:.2f} | routed − random_mix {ci(C2['routed'], C2['random_mix'], pid2)} | ≥ +0.5 | {bar('R1a', stu, d >= 0.5)} |")
        d = acc2["routed"]["ALL"] - acc2["union"]["ALL"]; say(f"| union | {acc2['union']['ALL']:.2f} | routed − union {ci(C2['routed'], C2['union'], pid2)} | ≥ −0.5 | {bar('R1b', stu, d >= -0.5)} |")
        say(f"| {sr} | {acc2[sr]['ALL']:.2f} | s_routed − routed {ci(C2[sr], C2['routed'], pid2)} | descriptive | R1d |")
        s_rer = cov["s_rerouted"][stu]; say(f"S-rule reroutes {len(s_rer)}: {' '.join(s_rer)}; per language s_routed − routed where the rules differ: " +
            ", ".join(f"{l} {acc2[sr][l] - acc2['routed'][l]:+.1f}" for l in LANGS if (l in s_rer) != (l in RER)))
    f = H / f"results/floor50_{stu}_oracle_s1.json"
    if f.exists():
        acc3, C3, pid3 = load(f); orc = f"oracle_{stu}"; d = acc3[orc]["ALL"] - acc3["routed"]["ALL"]
        orr = json.load(open(H / f"runs/oracle_{stu}_route.json"))["route"]
        say(f"\n**R1c** oracle − routed {ci(C3[orc], C3['routed'], pid3)} (bar ≤ +1.0) → {bar('R1c', stu, d <= 1.0)}; oracle picks translated in "
            f"{sum(v == 'translated' for v in orr.values())} languages: {' '.join(sorted(l for l, v in orr.items() if v == 'translated'))}")
    f = H / f"results/floor50_{stu}_nllb_s1.json"
    if f.exists():
        acc4, C4, pid4 = load(f); g4 = {l: acc4["own_unlabelled"][l] - acc4["nllb_own"][l] for l in LANGS}
        n_l1 = sum(g4[l] > 0 for l in OWN_ROUTED); d = acc4["own_unlabelled"]["ALL"] - acc4["nllb_own"]["ALL"]
        say("\n| levelled (within one evaluation) | ALL |"); say("|---|---|")
        for k in ("translated", "own_unlabelled", "nllb_own", "nllb_gold"): say(f"| {k} | {acc4[k]['ALL']:.2f} |")
        say(f"\n**L1** own − nllb_own {ci(C4['own_unlabelled'], C4['nllb_own'], pid4)} (≥ +0.5) and own > nllb_own in {n_l1}/44 own-routed languages (≥ 35) → {bar('L1', stu, d >= 0.5 and n_l1 >= 35)}")
        say(f"**L2** nllb_own − nllb_gold {ci(C4['nllb_own'], C4['nllb_gold'], pid4)} (author effect under one translator)")
        say(f"**L3** translated − nllb_gold {ci(C4['translated'], C4['nllb_gold'], pid4)} (translator effect on the same human solutions)")
        say("per-language own − nllb_own: " + ", ".join(f"{l} {g4[l]:+.1f}" for l in sorted(LANGS, key=A.get)))
    f = H / f"results/floor50_{stu}_mgsm_human_s1.json"
    if f.exists():
        g = json.load(open(f))["arms"]; say("\nMGSM human ALL: " + ", ".join(f"{k} {v['accuracy']['ALL'] * 100:.2f}" for k, v in g.items()))
    say()
for src in ("own", "gold"):
    f = H / f"runs/nllb_{src}_filter.json"
    if f.exists():
        d = json.load(open(f)); langs_f = [l for l in d if l != "ALL"]
        low = [f"{l} {d[l]['kept_pct']}%" for l in langs_f if d[l]["kept_pct"] < 50]
        say(f"NLLB quality gate ({src}): kept {d['ALL']['kept']}/{d['ALL']['rows']} rows ({d['ALL']['kept_pct']}%), per-language "
            f"{min(d[l]['kept_pct'] for l in langs_f)}-{max(d[l]['kept_pct'] for l in langs_f)}%; failures {d['ALL']['failed']}"
            + (f"; UNDER 50%: {', '.join(low)}" if low else ""))
for src in ("own", "gold"):
    f = H / f"runs/nllb_{src}_fidelity.json"
    if f.exists():
        d = json.load(open(f))
        n = sum(v["n"] for v in d.values())
        say(f"NLLB translation ({src}, {len(d)} languages): gate passed in pass 1 {100 * sum(v['pass1_ok'] for v in d.values()) / n:.1f}%, "
            f"pass 2 +{100 * sum(v['pass2_ok'] for v in d.values()) / n:.1f}%, sentence mix +{100 * sum(v.get('pass3_ok', 0) for v in d.values()) / n:.1f}%; "
            f"{st.mean(v['solutions_per_s'] for v in d.values()):.1f} solutions/s")
say("\n## Verdicts\n" + ("\n".join(f"- {k}: {'HOLDS' if v else 'FAILS'}" for k, v in verdict.items()) or "- none yet"))
say.write(out_dir(H) / ("FLOOR50_RESULTS_s1.md" if MAIN == "main" else f"FLOOR50_RESULTS_{MAIN}_s1.md"))
