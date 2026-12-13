"""Stage 3 (seconds): the G-bars from results/gemma_<student>_pipeline_<tag>.json. Read-only on the results.
The bars are in README.md; every bar prints HOLDS / FAILS.  -> gemma/GEMMA_RESULTS_<tag>.md

    python -m icm.experiments.q11_when_does_native_beat_translated.s3_gemma_writer.score [tag, default s1]
"""
import json
import statistics as st
import sys

from ..common import GEMMA as G
from ..common import Report, out_dir, rank

TAG = sys.argv[1] if len(sys.argv) > 1 else "s1"
cov = json.load(open(G / "runs/coverage.json")); A, route, TAU = cov["A_gemma"], cov["route"], cov["tau"]
L = [l for l in route if l != "en"]
verdict = {}
say = Report()

say(f"# Gemma-generator results (tag {TAG})\n")
below = [l for l in L if route[l] == "translated"]
say(f"Languages below τ={TAU} by Gemma agreement ({len(below)}/24): {', '.join(f'{l} {A[l]:.2f}' for l in sorted(below, key=A.get))}\n")
for student in ("Qwen3-14B-Base", "Mistral-Nemo-Base-2407"):
    f = G / f"results/gemma_{student}_pipeline_{TAG}.json"
    if not f.exists():
        say(f"## {student}: no result file yet\n"); continue
    arms = json.load(open(f))["arms"]
    acc = {a.rsplit("_s", 1)[0]: {l: v * 100 for l, v in arms[a]["accuracy"].items()} for a in arms if a != "base"}
    T, O = acc["translated"], acc["gemma_own_unlabelled"]; R = acc.get("gemma_routed"); Gd = acc.get("gemma_gold_filtered")
    gain = {l: O[l] - T[l] for l in L}
    say(f"## {student}\n")
    say("| arm | ALL |"); say("|---|---|")
    for name, a in (("translated", T), ("gemma_own_unlabelled", O), ("gemma_routed", R), ("gemma_gold_filtered", Gd)):
        if a: say(f"| {name} | {a['ALL']:.2f} |")
    say("\nper-language gemma_own − translated (A_gemma): " + ", ".join(f"{l} {gain[l]:+.1f} ({A[l]:.2f})" for l in sorted(L, key=A.get)))
    agree = sum((gain[l] > 0) == (A[l] >= TAU) for l in L); verdict[f"G1/{student}"] = agree >= 18
    say(f"\n**G1** sign agreement with the frozen floor: {agree}/24 → {'HOLDS' if agree >= 18 else 'FAILS'}")
    rho = st.correlation(rank([gain[l] for l in L]), rank([A[l] for l in L])); verdict[f"G2/{student}"] = rho >= 0.5
    say(f"**G2** Spearman(gain, A_gemma): {rho:+.2f} → {'HOLDS' if rho >= 0.5 else 'FAILS'}")
    if R and 3 <= len(below) <= 21:
        d = R["ALL"] - max(O["ALL"], T["ALL"]); verdict[f"G3/{student}"] = d >= 0.5
        say(f"**G3** routed − max(own, translated): {d:+.2f} → {'HOLDS' if d >= 0.5 else 'FAILS'}")
    else:
        say("**G3** not evaluated (one-sided split or routed arm missing)")
    if Gd:
        say(f"**G4** correctness premium gold − own: {Gd['ALL'] - O['ALL']:+.2f}; native wins in {sum(g > 0 for g in gain.values())}/24 languages")
    m = G / f"results/gemma_{student}_mgsm_human_{TAG}.json"
    if m.exists():
        ma = json.load(open(m))["arms"]; say("MGSM human ALL: " + ", ".join(f"{a} {ma[a]['accuracy']['ALL'] * 100:.2f}" for a in ma))
    say()
say("## Verdicts\n" + "\n".join(f"- {k}: {'HOLDS' if v else 'FAILS'}" for k, v in verdict.items()))
say.write(out_dir(G) / f"GEMMA_RESULTS_{TAG}.md")
