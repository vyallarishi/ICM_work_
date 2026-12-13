"""Block 5. Student dependence of the crossing point (38 languages, seed 1, pure arms own vs translated).
Per student and signal (A, S, Qwen chain correctness): (i) the threshold maximising sign accuracy (ties -> midpoint,
tied range reported), (ii) a logistic fit of P(native wins) on the signal (crossing point = P 0.5; small ridge
because the classes are nearly separable), (iii) the zero crossing of a straight-line fit of gain on the signal
restricted to the languages with |gain| < 10. Language-bootstrap 95% intervals (2,000 resamples of the 38 languages)
for (i)-(iii). Then: Spearman / Pearson between students' gain vectors, the level shift between students, and the
languages where students disagree on the sign. Finally the in-mix evidence from the trained routed and oracle arms.
-> student_dependence.{json,md}"""
from .common import *

rng = np.random.default_rng(20261124)
D = floor_data(); L = sorted(D["langs"], key=lambda l: D["sig"]["A"][l]); lang = D["lang"]
gain = {st: {l: D["acc"][st]["own_unlabelled"][l] - D["acc"][st]["translated"][l] for l in L} for st in STUDENTS}
SIGS = {"A": "A", "S": "S", "corr": "chain correctness"}; res = {}; tr = []


def linzero(x, g):
    m = np.abs(g) < 10
    if m.sum() < 3: return float("nan")
    b, a = np.polyfit(x[m], g[m], 1); return -a / b if b else float("nan")


for st in STUDENTS:
    res[st] = {}
    for k in SIGS:
        x = np.array([D["sig"][k][l] for l in L]); g = np.array([gain[st][l] for l in L]); y = (g > 0).astype(float)
        t, acc, tlo, thi = sign_threshold(list(x), list(g)); x50, slope, _, _ = logistic_fit(x, y); z = linzero(x, g)
        bt, bx, bz = [], [], []
        for _ in range(2000):
            i = rng.integers(0, len(L), len(L))
            if y[i].min() == y[i].max(): continue
            bt.append(sign_threshold(list(x[i]), list(g[i]))[0]); bx.append(logistic_fit(x[i], y[i])[0]); bz.append(linzero(x[i], g[i]))
        q = lambda v: [float(a) for a in np.nanpercentile(v, [2.5, 97.5])]
        res[st][k] = {"sign_t": t, "sign_acc": acc, "sign_tied": [tlo, thi], "sign_t_boot": q(bt), "logit_x50": x50, "logit_x50_boot": q(bx), "logit_slope": slope,
                      "lin_zero": z, "lin_zero_boot": q(bz), "n_neg": int((g < 0).sum())}
        r = res[st][k]
        tr.append([st, SIGS[k], f"{t:.3f} (tied {tlo:.3f}–{thi:.3f}); {round(acc * 38)}/38; boot [{r['sign_t_boot'][0]:.3f}, {r['sign_t_boot'][1]:.3f}]",
                   f"{x50:.3f} [{r['logit_x50_boot'][0]:.3f}, {r['logit_x50_boot'][1]:.3f}]", f"{z:.3f} [{r['lin_zero_boot'][0]:.3f}, {r['lin_zero_boot'][1]:.3f}]"])
md = ["# Student dependence of the crossing point (38 languages, seed 1)\n",
      "Sources: pure arms from `fir_round3/results/ctrl_{Qwen3-14B-Base,Mistral-Nemo-Base-2407}_floor_s1.json` and `fir_round3/results/floor_gemma-3-12b-pt-text_floor_s1.json`; "
      "signals as in `boundary_floor38.md`. Frozen thresholds for comparison: A 0.830 (all students); S 0.847 (Qwen), 0.718 (Mistral, Gemma) "
      "(`s4_controls/inputs/floor_inputs.json`). Intervals: bootstrap over the 38 languages.\n",
      "## Where native starts to win, per student (pure arms)\n",
      md_table(["student", "signal", "threshold maximising sign accuracy", "logistic crossing P(native wins)=0.5 [boot]", "zero of linear fit, |gain|<10 [boot]"], tr), "",
      "Languages with a negative gain: " + "; ".join(f"{st} {res[st]['A']['n_neg']}" for st in STUDENTS) + ".\n"]
# ordering across students
pairs = [("Qwen", "Mistral"), ("Qwen", "Gemma"), ("Mistral", "Gemma")]; tr = []; res["between"] = {}
for a, b in pairs:
    ga = np.array([gain[a][l] for l in L]); gb = np.array([gain[b][l] for l in L]); ne = np.array([l != "en" for l in L]); noam = np.array([l != "am" for l in L])
    slope, icpt = np.polyfit(ga, gb, 1); dis = [l for l in L if (gain[a][l] > 0) != (gain[b][l] > 0)]
    res["between"][f"{a}-{b}"] = {"spearman38": spearman(ga, gb), "pearson38": float(np.corrcoef(ga, gb)[0, 1]), "spearman_no_am": spearman(ga[noam], gb[noam]),
                                  "mean_shift": float((gb - ga).mean()), "slope": float(slope), "intercept": float(icpt), "sign_disagree": dis}
    tr.append([f"{a} vs {b}", f"{spearman(ga, gb):+.3f}", f"{spearman(ga[noam], gb[noam]):+.3f}", f"{np.corrcoef(ga, gb)[0, 1]:+.3f}", f"{(gb - ga).mean():+.2f}", f"{slope:.2f} × + {icpt:+.2f}",
               f"{len(dis)}: {' '.join(dis)}"])
md += ["## Is the ordering of languages the same across students?\n",
       md_table(["pair", "Spearman of gains (38)", "Spearman without am", "Pearson", "mean gain shift (second − first)", "second ≈ slope × first + intercept", "languages with opposite sign"], tr), ""]
# Spearman within the boundary zone only
zone = [l for l in L if 0.70 <= D["sig"]["A"][l] <= 0.905]
md += [f"Within the {len(zone)} languages with A between 0.71 and 0.91 ({' '.join(zone)}): " +
       "; ".join(f"{a}–{b} Spearman {spearman([gain[a][l] for l in zone], [gain[b][l] for l in zone]):+.2f}" for a, b in pairs) + ".\n"]
# in-mix evidence
md += ["## In-mix evidence on where the crossing is (trained routed and oracle arms)\n",
       "The pure-arm crossing above compares an all-native with an all-translated model. The trained routed arm (7 languages translated) and oracle arm change the data of single "
       "languages inside an otherwise native mixture; per language, 'translated better in mix' is routed − own (rule-rerouted languages) or the arm that trains the language on "
       "translated data minus the arm that trains it on native data, same evaluation job. Full table: `decomposition.md`.\n"]
tr = []
for st in STUDENTS:
    a = D["arms"][st]; ev = {}
    for l in L:
        m = lang == l; rr = D["route"][l] == "translated"
        if rr:
            ev[l] = ("routed − own", paired_ci(a["routed"][m] - a["own_unlabelled"][m], rng))
        elif "oracle" in a and D["oracle_route"][st][l] == "translated":
            ev[l] = ("oracle − routed", paired_ci(a["oracle"][m] - a["routed"][m], rng))
    sig_t = [l for l in ev if ev[l][1][1] > 0]; sig_n = [l for l in ev if ev[l][1][2] < 0]; ns = [l for l in ev if l not in sig_t + sig_n]
    hiA = max((D["sig"]["A"][l], l) for l in sig_t); hiS = max((D["sig"]["S"][l], l) for l in sig_t)
    tr.append([st, len(ev), f"{len(sig_t)}: {' '.join(sig_t)}", " ".join(f"{l} ({ev[l][1][0]:+.1f})" for l in ns) or "none", " ".join(sig_n) or "none",
               f"A {hiA[0]:.3f} ({hiA[1]}), S {hiS[0]:.3f} ({hiS[1]})", " ".join(l for l in L if l not in ev and D["sig"]["A"][l] <= hiA[0]) or "none"])
    res[st]["in_mix"] = {"tested": list(ev), "translated_better_sig": sig_t, "not_sig": ns, "native_better_sig": sig_n, "highest_A_sig": hiA, "highest_S_sig": hiS}
md += [md_table(["student", "languages with an in-mix comparison", "translated better, CI excludes 0", "CI includes 0 (point estimate, + = translated better)", "native better, CI excludes 0",
                 "highest signal value among the significant translated wins", "untested languages below that A"], tr), "",
       "No language has in-mix evidence for native being better; languages above the listed values were never trained on translated data inside a native mixture, so the in-mix crossing "
       "is bounded from below only.\n"]
json.dump(res, open(OUT / "student_dependence.json", "w"), indent=1, default=float)
(OUT / "student_dependence.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md[4:]))
