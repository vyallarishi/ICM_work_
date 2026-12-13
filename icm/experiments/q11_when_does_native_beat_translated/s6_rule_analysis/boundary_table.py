"""Block 1. Boundary table: one row per language.
 (a) the 38-language floor set (seed 1; students Qwen, Mistral, Gemma)  -> boundary_floor38.{csv,md}
 (b) core-24 (two seeds; Qwen, Mistral) and the 42 held-out languages (transfer; Qwen, Mistral)
                                                                         -> boundary_core24_heldout.{csv,md}
Gain = own_unlabelled - translated in points; CI = 95% paired bootstrap over that language's test problems
(10,000 resamples). 'oracle' = the arm with the higher test accuracy in the same evaluation (uses test labels).
cost = accuracy of the better arm minus accuracy of the arm the rule picks (0 when the rule is right).
trained_cost (Qwen, Mistral) = trained oracle arm - trained routed arm in that language."""
import csv
from .common import *

rng = np.random.default_rng(20261120)
D = floor_data(); L = sorted(D["langs"], key=lambda l: D["sig"]["A"][l]); lang = D["lang"]
ch = jl(OUT / "chain_correctness.json")["qwen"]
covQ = jl(F / "results/arms_core24_coverage.json")["own_unlabelled"]; covF = jl(N / "floor/runs/coverage.json")["extension_own_coverage"]
corr_arm = {l: v["correct"] / v["kept"] for l, v in {**covQ, **covF}.items()}
rows = []
for l in L:
    m = lang == l; s = D["sig"]
    r = {"lang": l, "group": D["group"][l], "n_test": D["n"][l], "A": s["A"][l], "S": s["S"][l], "corr": s["corr"][l],
         "corr_train_arm": corr_arm[l], "logweb": s["logweb"][l], "A_margin": s["A"][l] - TAU,
         "rule_A": "native" if D["route"][l] == "own_unlabelled" else "translated"}
    for st in STUDENTS:
        a = D["arms"][st]; g, lo, hi = paired_ci(a["own_unlabelled"][m] - a["translated"][m], rng)
        thr = D["s_thr"][st]; s_nat = s["S"][l] >= thr; a_nat = r["rule_A"] == "native"
        r.update({f"{st}_trans": 100 * a["translated"][m].mean(), f"{st}_own": 100 * a["own_unlabelled"][m].mean(),
                  f"{st}_gain": g, f"{st}_lo": lo, f"{st}_hi": hi, f"{st}_ci_excl0": lo > 0 or hi < 0,
                  f"{st}_oracle": "native" if g > 0 else "translated" if g < 0 else "tie",
                  f"{st}_A_right": a_nat == (g > 0), f"{st}_A_cost": 0.0 if a_nat == (g > 0) else abs(g),
                  f"{st}_S_thr": thr, f"{st}_S_margin": s["S"][l] - thr, f"{st}_rule_S": "native" if s_nat else "translated",
                  f"{st}_S_right": s_nat == (g > 0), f"{st}_S_cost": 0.0 if s_nat == (g > 0) else abs(g)})
        if st in D["eval1"]:
            e = D["eval1"][st]; g1, lo1, hi1 = paired_ci(e["own_unlabelled"][m] - e["translated"][m], rng)
            r.update({f"{st}_gain_eval1": g1, f"{st}_lo_eval1": lo1, f"{st}_hi_eval1": hi1,
                      f"{st}_oracle_arm_route": "native" if D["oracle_route"][st][l] == "own_unlabelled" else "translated"})
            c, clo, chi = paired_ci(a["oracle"][m] - a["routed"][m], rng)
            r.update({f"{st}_trained_cost": c, f"{st}_trained_cost_lo": clo, f"{st}_trained_cost_hi": chi})
    rows.append(r)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(OUT / "boundary_floor38.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

md = ["# Boundary table, 38-language floor set (seed 1)\n",
      "Sources: A, rule route `floor/runs/coverage.json`; S, S thresholds `s4_controls/inputs/floor_inputs.json`; "
      "chain correctness `rule_analysis/chain_correctness.json` (corr_pool, from the full66 Qwen record); web share "
      "`data/findings/results/language_selection.json` (cc_pct; English has no entry); arms "
      "`fir_round3/results/ctrl_{Qwen3-14B-Base,Mistral-Nemo-Base-2407}_floor_s1.json`, "
      "`fir_round3/results/floor_gemma-3-12b-pt-text_floor_s1.json`. n = 1,317 test problems per language (km: 1,316). "
      "Gain = own − translated, points, [95% paired bootstrap CI]. ✗ = the rule's choice is the lower arm. "
      "Rows sorted by A; the line marks τ = 0.830.\n",
      "## Signals and the A-rule\n"]
hdr = ["lang", "grp", "A", "A−τ", "S", "corr", "log10 web", "rule(A)"] + [f"{st} gain [CI]" for st in STUDENTS] + [f"{st} A-rule" for st in STUDENTS] + ["A-cost Q/M/G"]
tr, crossed = [], False
for r in rows:
    if not crossed and r["A"] >= TAU:
        tr.append(["**τ**"] + ["—"] * (len(hdr) - 1)); crossed = True
    tr.append([r["lang"], r["group"], f(r["A"], 3, 0), f(r["A_margin"], 3), f(r["S"], 3, 0), f(r["corr"], 3, 0), f(r["logweb"], 2), r["rule_A"]]
              + [f"{'**' if r[f'{st}_ci_excl0'] else ''}{f(r[f'{st}_gain'], 1)}{'**' if r[f'{st}_ci_excl0'] else ''} [{f(r[f'{st}_lo'], 1)}, {f(r[f'{st}_hi'], 1)}]" for st in STUDENTS]
              + ["ok" if r[f"{st}_A_right"] else "✗" for st in STUDENTS]
              + ["/".join(f(r[f"{st}_A_cost"], 1, 0) for st in STUDENTS)])
md += [md_table(hdr, tr), "\nBold gain = CI excludes zero.\n", "## The S-rule (thresholds 0.847 Qwen, 0.718 Mistral and Gemma) and the trained oracle arm\n"]
hdr = ["lang", "S", "S−0.847", "S−0.718", "S-rule Qwen", "S-rule M/G", "S right Q/M/G", "S-cost Q/M/G", "oracle arm's route Q/M (seed-1 winners, 1st eval)",
       "trained oracle − routed, Qwen [CI]", "Mistral [CI]"]
tr = []
for r in rows:
    tr.append([r["lang"], f(r["S"], 3, 0), f(r["Qwen_S_margin"], 3), f(r["Mistral_S_margin"], 3), r["Qwen_rule_S"], r["Mistral_rule_S"],
               "/".join("ok" if r[f"{st}_S_right"] else "✗" for st in STUDENTS), "/".join(f(r[f"{st}_S_cost"], 1, 0) for st in STUDENTS),
               r["Qwen_oracle_arm_route"][:5] + "/" + r["Mistral_oracle_arm_route"][:5],
               f"{f(r['Qwen_trained_cost'], 1)} [{f(r['Qwen_trained_cost_lo'], 1)}, {f(r['Qwen_trained_cost_hi'], 1)}]",
               f"{f(r['Mistral_trained_cost'], 1)} [{f(r['Mistral_trained_cost_lo'], 1)}, {f(r['Mistral_trained_cost_hi'], 1)}]"])
md += [md_table(hdr, tr), ""]
tot = ["## Totals\n", md_table(["student", "A-rule right", "S-rule right", "oracle picks translated", "mean A-cost (pts, /38)", "mean S-cost (pts, /38)"],
       [[st, f"{sum(r[f'{st}_A_right'] for r in rows)}/38", f"{sum(r[f'{st}_S_right'] for r in rows)}/38", sum(r[f"{st}_gain"] < 0 for r in rows),
         f(np.mean([r[f"{st}_A_cost"] for r in rows]), 2, 0), f(np.mean([r[f"{st}_S_cost"] for r in rows]), 2, 0)] for st in STUDENTS])]
md += tot
(OUT / "boundary_floor38.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(tot))

# ---------- (b) core-24 (two seeds) and the 42 held-out languages ----------
ag = jl(N / "hypotheses/agreement.json")["full66"]; sel = language_selection()
web = {l["code"]: l["cc_pct"] for v in list(sel["core"]["tiers"].values()) + list(sel["extension"]["per_tier"].values()) for l in (v["langs"] if isinstance(v, dict) else v)}
rows2 = []
for tset, label in (("pipeline", "core24"), ("heldout", "heldout42")):
    elang, epid = load_eval(F / f"runs_core24/eval_{tset}.jsonl"); res = {}
    for st, tag in (("Qwen", "wave2"), ("Mistral", "wave2a")):
        g = load_result(F / f"results/core24_{STUDENTS[st]}_{tset}_gold.json", len(elang)); w = load_result(F / f"results/core24_{STUDENTS[st]}_{tset}_{tag}.json", len(elang))
        res[st] = {**{k: v for k, v in g.items() if k.startswith("translated")}, **{k: v for k, v in w.items() if k.startswith("own_unlabelled")}}
    for l in sorted(set(elang), key=lambda l: ag[l]["A"]):
        m = elang == l
        r = {"set": label, "lang": l, "n_test": int(m.sum()), "A": ag[l]["A"], "A_margin": ag[l]["A"] - TAU, "S": ag[l]["S"], "corr": ch[l]["corr_pool"],
             "logweb": math.log10(web[l]) if l in web else None, "rule_A": "native" if ag[l]["A"] >= TAU else "translated"}
        for st in res:
            a = res[st]; d = {}
            for sd in ("s1", "s2"):
                d[sd] = a[f"own_unlabelled_{sd}"][m] - a[f"translated_{sd}"][m]
                r[f"{st}_gain_{sd}"], r[f"{st}_lo_{sd}"], r[f"{st}_hi_{sd}"] = paired_ci(d[sd], rng)
            g, lo, hi = paired_ci((d["s1"] + d["s2"]) / 2, rng)
            r.update({f"{st}_gain": g, f"{st}_lo": lo, f"{st}_hi": hi, f"{st}_ci_excl0": lo > 0 or hi < 0,
                      f"{st}_seed_sign_agree": (r[f"{st}_gain_s1"] > 0) == (r[f"{st}_gain_s2"] > 0),
                      f"{st}_A_right": (r["rule_A"] == "native") == (g > 0), f"{st}_A_cost": 0.0 if (r["rule_A"] == "native") == (g > 0) else abs(g),
                      f"{st}_S_right": (ag[l]["S"] >= D["s_thr"][st]) == (g > 0)})
        rows2.append(r)
keys = list(dict.fromkeys(k for r in rows2 for k in r))
with open(OUT / "boundary_core24_heldout.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows2)
md = ["# Boundary table, core-24 trainings: core test (25 languages) and the 42 held-out languages\n",
      "Sources: `data/findings/results/core24_<student>_{pipeline,heldout}_gold.json` (translated_s1/s2) and `_wave2.json` (Qwen) / `_wave2a.json` "
      "(Mistral) (own_unlabelled_s1/s2); eval rows `data/findings/runs_core24/eval_{pipeline,heldout}.jsonl`; A, S `hypotheses/agreement.json` full66. "
      "The models were trained on the 25 core languages only, so on the held-out set the gain is a *transfer* gain (no data in that language in "
      "either arm) and 'rule right' only asks whether sign(A − 0.830) predicts its sign. The Gemma student has only translated arms here, so no gain. "
      "Gain = seed mean of own − translated [95% paired bootstrap CI over problems; seed noise is not in the CI]; s1 / s2 = the two seeds.\n"]
for label in ("core24", "heldout42"):
    md.append(f"## {label}\n"); tr = []
    for r in [r for r in rows2 if r["set"] == label]:
        tr.append([r["lang"], f(r["A"], 3, 0), f(r["A_margin"], 3), f(r["S"], 3, 0), f(r["corr"], 3, 0), f(r["logweb"], 2), r["rule_A"]] +
                  [x for st in ("Qwen", "Mistral") for x in (f"{'**' if r[f'{st}_ci_excl0'] else ''}{f(r[f'{st}_gain'], 1)}{'**' if r[f'{st}_ci_excl0'] else ''} [{f(r[f'{st}_lo'], 1)}, {f(r[f'{st}_hi'], 1)}]",
                   f"{f(r[f'{st}_gain_s1'], 1)} / {f(r[f'{st}_gain_s2'], 1)}", "ok" if r[f"{st}_A_right"] else "✗")])
    md += [md_table(["lang", "A", "A−τ", "S", "corr", "log10 web", "rule(A)", "Qwen gain [CI]", "Qwen s1 / s2", "Qwen A-rule", "Mistral gain [CI]", "Mistral s1 / s2", "Mistral A-rule"], tr), ""]
    sub = [r for r in rows2 if r["set"] == label]
    for st in ("Qwen", "Mistral"):
        line = (f"{label} {st}: A-rule right {sum(r[f'{st}_A_right'] for r in sub)}/{len(sub)}; S-rule right {sum(r[f'{st}_S_right'] for r in sub)}/{len(sub)}; "
                f"seed signs agree {sum(r[f'{st}_seed_sign_agree'] for r in sub)}/{len(sub)}; CI excludes 0 in {sum(r[f'{st}_ci_excl0'] for r in sub)}/{len(sub)}")
        md.append("- " + line); print(line)
    md.append("")
(OUT / "boundary_core24_heldout.md").write_text("\n".join(md) + "\n", encoding="utf-8")
