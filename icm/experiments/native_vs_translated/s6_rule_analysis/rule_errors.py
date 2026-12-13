"""Block 3. Rule errors: languages where the rule's choice and the per-language test winner ('oracle') differ.
Per student and per rule (frozen A-rule tau=0.830; frozen S-rule 0.847 / 0.718 / 0.718). For each error: gain
own - translated with its 95% paired bootstrap CI ('real' if the CI excludes zero, else 'coin flip'), the cost
in that language (|gain|) and in overall points (|gain|/38; and prompt-weighted). Totals per student, with a
problem-clustered bootstrap CI on the summed cost, and a cross-fitted oracle (winner chosen on one random half
of the problems, scored on the other half; 400 splits) that removes the oracle's selection-on-test bias.
Also the same count on the first evaluation of the same adapters. -> rule_errors.{csv,md}"""
import csv
from .common import *

rng = np.random.default_rng(20261121)
D = floor_data(); L = sorted(D["langs"], key=lambda l: D["sig"]["A"][l]); lang, pid = D["lang"], D["pid"]
R = {r["lang"]: r for r in csv.DictReader(open(OUT / "boundary_floor38.csv"))}
rows, md = [], ["# Rule errors (38-language floor set, seed 1)\n",
                "Sources: `rule_analysis/boundary_floor38.csv` (from `fir_round3/results/ctrl_*_floor_s1.json`, `fir_round3/results/floor_gemma-3-12b-pt-text_floor_s1.json`, "
                "`floor/runs/coverage.json`, `s4_controls/inputs/floor_inputs.json`). Cost = accuracy of the better arm − accuracy of the arm the rule "
                "picks, from the two pure arms (recombination; block 4 validates it against the trained routed arm). 'real' = the gain's CI excludes zero.\n"]
summ = []
ids, inv = np.unique(pid, return_inverse=True)
for st in STUDENTS:
    a = D["arms"][st]; O, T = a["own_unlabelled"], a["translated"]
    gain = {l: 100 * (O[lang == l].mean() - T[lang == l].mean()) for l in L}
    oracle_nat = {l: gain[l] > 0 for l in L}
    rules = {"A": {l: D["route"][l] == "own_unlabelled" for l in L}, "S": {l: D["s_route"][st][l] == "own_unlabelled" for l in L}}
    md.append(f"## {st} student\n")
    md.append(f"Oracle picks translated in {sum(not v for v in oracle_nat.values())} languages: {' '.join(l for l in L if not oracle_nat[l])}. "
              f"A-rule picks translated in {sum(not v for v in rules['A'].values())}; S-rule in {sum(not v for v in rules['S'].values())} ({' '.join(l for l in L if not rules['S'][l])}).")
    if st in D["eval1"]:
        e = D["eval1"][st]; g1 = {l: e["own_unlabelled"][lang == l].mean() - e["translated"][lang == l].mean() for l in L}
        md.append(f"First evaluation of the same adapters (`{SRC[st + '_eval1']}`): translated ahead in {sum(g1[l] < 0 for l in L)} ({' '.join(l for l in L if g1[l] < 0)}), "
                  f"exact ties {sum(g1[l] == 0 for l in L)} ({' '.join(l for l in L if g1[l] == 0) or 'none'}). "
                  f"The trained oracle arm's route (`floor_inputs.json` oracle_route) sends {sum(v == 'translated' for v in D['oracle_route'][st].values())} to translated "
                  f"({' '.join(l for l in L if D['oracle_route'][st][l] == 'translated')}).")
    md.append("")
    for rn, rule in rules.items():
        errs = [l for l in L if rule[l] != oracle_nat[l]]; tr = []
        for l in errs:
            r = R[l]; g, lo, hi = float(r[f"{st}_gain"]), float(r[f"{st}_lo"]), float(r[f"{st}_hi"]); real = lo > 0 or hi < 0
            margin = float(r["A_margin"]) if rn == "A" else float(r[f"{st}_S_margin"])
            row = {"student": st, "rule": rn, "lang": l, "rule_choice": "native" if rule[l] else "translated", "oracle": "native" if oracle_nat[l] else "translated",
                   "margin_to_threshold": margin, "gain": g, "lo": lo, "hi": hi, "real_error": real, "cost_lang": abs(g), "cost_overall_eq": abs(g) / 38,
                   "cost_overall_prompt": abs(g) * D["n"][l] / len(lang)}
            rows.append(row)
            tr.append([l, row["rule_choice"], row["oracle"], f(margin, 3), f"{f(g, 1)} [{f(lo, 1)}, {f(hi, 1)}]", "real" if real else "coin flip", f(abs(g), 2, 0), f(abs(g) / 38, 3, 0)])
        chosen = recombine(a, lang, rule); best = recombine(a, lang, oracle_nat)
        tot, tlo, thi = cluster_ci_langmean(best - chosen, pid, lang, L, rng)
        real_cost = sum(r["cost_overall_eq"] for r in rows if r["student"] == st and r["rule"] == rn and r["real_error"])
        # cross-fitted oracle: pick winners on a random half of the problems, score on the other half
        xs = []
        for _ in range(400):
            half = rng.permutation(len(ids)) < len(ids) // 2; ma = half[inv]; v = 0.0
            for fit, test in ((ma, ~ma), (~ma, ma)):
                for l in L:
                    m = lang == l; nat = O[m & fit].mean() > T[m & fit].mean()
                    v += ((O if nat else T)[m & test].mean() - chosen[m & test].mean()) / len(L) / 2
            xs.append(100 * v)
        md += [f"### {rn}-rule: {len(errs)} disagreements with the oracle" + (f" (sign accuracy {38 - len(errs)}/38)"), "",
               md_table(["lang", "rule picks", "oracle picks", "margin to threshold", "gain own − translated [CI]", "verdict", "cost in that language (pts)", "cost overall (pts, weight 1/38)"], tr) if tr else "(none)", "",
               f"Sum of the avoidable cost: **{tot:.2f}** overall points (equal weight per language) [95% CI {tlo:+.2f}, {thi:+.2f}; the point estimate is ≥ 0 by construction, the CI resamples problems with the oracle's picks held fixed]; "
               f"from errors whose CI excludes zero: {real_cost:.2f}; from coin flips: {tot - real_cost:.2f}. "
               f"Cross-fitted oracle − rule (winner picked on half the problems, scored on the other half): {np.mean(xs):+.2f} (sd over splits {np.std(xs):.2f}).", ""]
        summ.append([st, rn, len(errs), sum(1 for r in rows if r["student"] == st and r["rule"] == rn and r["real_error"]), f"{tot:.2f} [{tlo:+.2f}, {thi:+.2f}]", f"{real_cost:.2f}", f"{np.mean(xs):+.2f}"])
    if st in D["eval1"]:
        md += [f"Trained arms, same evaluation: oracle arm − routed arm per language is in `boundary_floor38.md` (second table); summed over the languages where the two arms' "
               f"routes differ ({' '.join(l for l in L if (D['oracle_route'][st][l] == 'own_unlabelled') != rules['A'][l])}) and over all 38, see `decomposition.md`.", ""]
md += ["## Summary\n", md_table(["student", "rule", "disagreements", "of which real (CI excludes 0)", "avoidable cost, overall pts [CI]", "cost from real errors", "cross-fitted oracle − rule"], summ), ""]
with open(OUT / "rule_errors.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(OUT / "rule_errors.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
