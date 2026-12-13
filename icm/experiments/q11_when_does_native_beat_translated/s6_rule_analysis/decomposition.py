"""Block 7. Decomposition of the routed gain, trained arms only (seed 1, one evaluation job per student).
Per student: routed - own, routed - translated, routed - random_mix, oracle - routed (Qwen, Mistral): overall
(equal weight per language; prompt-weighted in the csv), split into the 7 translated-routed and 31 own-routed
languages, and per language (contribution = language difference / 38, 95% paired bootstrap CI over problems).
Also, for the 7 translated-routed languages, the 'mix bonus': the routed model (translated data for that language,
native data for the other 31) against the all-translated model in that same language.
-> decomposition.{csv,md}, decomposition.png"""
import csv
from .common import *

rng = np.random.default_rng(20261123)
D = floor_data(); L = sorted(D["langs"], key=lambda l: D["sig"]["A"][l]); lang, pid = D["lang"], D["pid"]
RER = [l for l in L if D["route"][l] == "translated"]; OWN = [l for l in L if l not in RER]
rows, md = [], ["# Decomposition of the routed gain (trained arms, 38 languages, seed 1)\n",
                "Sources: `fir_round3/results/ctrl_{Qwen3-14B-Base,Mistral-Nemo-Base-2407}_floor_s1.json`, `fir_round3/results/floor_gemma-3-12b-pt-text_floor_s1.json`; "
                "routes `floor/runs/coverage.json`, oracle routes `s4_controls/inputs/floor_inputs.json`. Overall = equal weight per language "
                "(the files' ALL is prompt-weighted and differs by < 0.01). CIs: problem-clustered bootstrap for sums over languages, paired bootstrap for single languages.\n"]
fig = {}
for st in STUDENTS:
    a = D["arms"][st]; comps = [("routed − own", "routed", "own_unlabelled"), ("routed − translated", "routed", "translated"), ("routed − random_mix", "routed", "random_mix")]
    if "oracle" in a:
        comps += [("oracle − routed", "oracle", "routed"), ("routed − union", "routed", "union")]
    md.append(f"## {st} student\n"); tr = []
    for name, x, y in comps:
        d = a[x] - a[y]; cells = [name]
        for gname, G in (("all 38", L), ("7 translated-routed", RER), ("31 own-routed", OWN)):
            m, lo, hi = cluster_ci_langmean(d * np.isin(lang, G), pid, lang, L, rng)   # contribution to the overall difference
            gm = 100 * np.mean([d[lang == l].mean() for l in G])
            cells.append(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" + ("" if gname == "all 38" else f" (group mean {gm:+.2f})"))
            rows.append({"student": st, "comparison": name, "unit": gname, "diff_or_contribution": m, "lo": lo, "hi": hi, "group_mean": gm})
        if name == "oracle − routed":
            diff = [l for l in L if (D["oracle_route"][st][l] == "own_unlabelled") != (D["route"][l] == "own_unlabelled")]
            m, lo, hi = cluster_ci_langmean(d * np.isin(lang, diff), pid, lang, L, rng)
            m2, lo2, hi2 = cluster_ci_langmean(d * ~np.isin(lang, diff), pid, lang, L, rng)
            note = (f"oracle − routed: the {len(diff)} languages the two arms route differently ({' '.join(diff)}) contribute {m:+.2f} [{lo:+.2f}, {hi:+.2f}]; "
                    f"the {38 - len(diff)} languages with identical data in both arms contribute {m2:+.2f} [{lo2:+.2f}, {hi2:+.2f}].")
        tr.append(cells)
        for l in L:
            m, lo, hi = paired_ci(d[lang == l], rng)
            rows.append({"student": st, "comparison": name, "unit": l, "diff_or_contribution": m / 38, "lo": lo / 38, "hi": hi / 38, "group_mean": m})
    md += [md_table(["comparison", "overall", "contribution of the 7 translated-routed", "contribution of the 31 own-routed"], tr), ""]
    if "oracle" in a:
        md += [note, ""]
    # per-language: which languages carry routed − own
    d = a["routed"] - a["own_unlabelled"]; per = {l: paired_ci(d[lang == l], rng) for l in L}; total = sum(per[l][0] for l in L) / 38
    fig[st] = per
    top = sorted(L, key=lambda l: -abs(per[l][0]))[:10]
    md += [f"**Which languages carry routed − own ({total:+.2f} overall).** Per-language difference [CI], contribution = difference / 38, share of the total:\n",
           md_table(["lang", "rule's route", "routed − own in that language [CI]", "contribution to overall", "share of total"],
                    [[l, "translated" if l in RER else "native", f"{per[l][0]:+.1f} [{per[l][1]:+.1f}, {per[l][2]:+.1f}]", f"{per[l][0] / 38:+.3f}", f"{100 * per[l][0] / 38 / total:.0f}%"] for l in top]), "",
           f"Own-routed languages (same data in both arms): {sum(per[l][0] > 0 for l in OWN)} up, {sum(per[l][0] < 0 for l in OWN)} down, "
           f"{sum(per[l][1] > 0 or per[l][2] < 0 for l in OWN)} of 31 with a CI excluding zero ({' '.join(f'{l} {per[l][0]:+.1f}' for l in OWN if per[l][1] > 0 or per[l][2] < 0) or 'none'}).", ""]
    # the mix bonus in the 7 translated-routed languages
    tr = []
    for l in RER:
        m = lang == l; T, O, R_ = (100 * a[k][m].mean() for k in ("translated", "own_unlabelled", "routed"))
        b, blo, bhi = paired_ci(a["routed"][m] - a["translated"][m], rng); g, glo, ghi = paired_ci(a["own_unlabelled"][m] - a["translated"][m], rng)
        i, ilo, ihi = paired_ci(a["own_unlabelled"][m] - a["routed"][m], rng)
        cells = [l, f"{T:.1f}", f"{O:.1f}", f"{R_:.1f}", f"{g:+.1f} [{glo:+.1f}, {ghi:+.1f}]", f"{i:+.1f} [{ilo:+.1f}, {ihi:+.1f}]", f"{b:+.1f} [{blo:+.1f}, {bhi:+.1f}]"]
        if "oracle" in a:
            o, olo, ohi = paired_ci(a["oracle"][m] - a["routed"][m], rng)
            cells.append(f"{'native' if D['oracle_route'][st][l] == 'own_unlabelled' else 'translated'}: {o:+.1f} [{olo:+.1f}, {ohi:+.1f}]")
        tr.append(cells)
        rows.append({"student": st, "comparison": "mix bonus routed − translated (language's data translated in both)", "unit": l, "diff_or_contribution": b / 38, "lo": blo / 38, "hi": bhi / 38, "group_mean": b})
    md += ["**The 7 translated-routed languages: pure-arm gain vs in-mix gain.** 'pure' compares the all-native model with the all-translated model; 'in mix' compares the all-native model "
           "with the routed model (this language's data translated, the 31 others native). The last column is the same language's translated data inside the two different mixtures.\n",
           md_table(["lang", "translated", "own", "routed", "pure: own − translated [CI]", "in mix: own − routed [CI]", "mix bonus: routed − translated [CI]"] + (["oracle arm (its route): oracle − routed [CI]"] if "oracle" in a else []), tr), ""]
    if "oracle" in a:
        tr = []
        for l in [l for l in OWN if D["oracle_route"][st][l] == "translated"]:
            m = lang == l; o, olo, ohi = paired_ci(a["oracle"][m] - a["routed"][m], rng); g, glo, ghi = paired_ci(a["translated"][m] - a["own_unlabelled"][m], rng)
            tr.append([l, f"{g:+.1f} [{glo:+.1f}, {ghi:+.1f}]", f"{o:+.1f} [{olo:+.1f}, {ohi:+.1f}]"])
        md += ["Languages the rule keeps native but the oracle arm trains on translated data (positive = translated data better for that language):\n",
               md_table(["lang", "pure arms: translated − own [CI]", "in mix: oracle arm (translated) − routed arm (native) [CI]"], tr), ""]
        tr = []
        for l in [l for l in RER if D["oracle_route"][st][l] == "own_unlabelled"]:
            m = lang == l; o, olo, ohi = paired_ci(a["oracle"][m] - a["own_unlabelled"][m], rng); r_, rlo, rhi = paired_ci(a["routed"][m] - a["oracle"][m], rng)
            x, xlo, xhi = paired_ci(a["random_mix"][m] - a["own_unlabelled"][m], rng)
            tr.append([l, f"{o:+.1f} [{olo:+.1f}, {ohi:+.1f}]", f"{r_:+.1f} [{rlo:+.1f}, {rhi:+.1f}]", f"{x:+.1f} [{xlo:+.1f}, {xhi:+.1f}]"])
        md += ["Control for the in-mix reading. Languages the rule routes to translated but the oracle arm keeps native: if the routed model's advantage came from the *other* "
               "rerouted languages, the oracle arm (which also reroutes some of them) would beat the all-native model here; it does not.\n",
               md_table(["lang", "oracle arm (native here) − all-native model [CI]", "routed arm (translated here) − oracle arm (native here) [CI]", "random_mix (18.4% translated) − all-native [CI]"], tr), ""]
    # what the frozen S-rule would change, read off the trained arms (extrapolation: no S-routed model was trained)
    snat = {l: D["s_route"][st][l] == "own_unlabelled" for l in L}
    keep = [l for l in RER if snat[l]]; add = [l for l in OWN if not snat[l]]
    m1, lo1, hi1 = cluster_ci_langmean((a["routed"] - a["own_unlabelled"]) * np.isin(lang, keep), pid, lang, L, rng) if keep else (0.0, 0.0, 0.0)
    line = (f"**Frozen S-rule (threshold {D['s_thr'][st]}) read against the trained arms.** It would leave native {len(keep)} of the 7 languages the A-rule reroutes "
            f"({' '.join(keep) or 'none'})" + (f"; in those the trained routed model is ahead of the all-native model by a summed {m1:+.2f} overall points [{lo1:+.2f}, {hi1:+.2f}]. " if keep else ". "))
    if add and "oracle" in a:
        tested = [l for l in add if D["oracle_route"][st][l] == "translated"]
        m2, lo2, hi2 = cluster_ci_langmean((a["oracle"] - a["routed"]) * np.isin(lang, tested), pid, lang, L, rng)
        line += (f"It would additionally reroute {' '.join(add)}; the oracle arm trains {' '.join(tested)} on translated data and is ahead of the routed arm there by a summed {m2:+.2f} [{lo2:+.2f}, {hi2:+.2f}]. ")
    elif add:
        line += f"It would additionally reroute {' '.join(add)} (no trained evidence). "
    else:
        line += "It reroutes no language the A-rule keeps native. "
    md += [line + "No S-routed model was trained (R1d not run), so this is an extrapolation that assumes per-language effects inside the mixture add up.", ""]
    rows.append({"student": st, "comparison": "routed − own in A-rerouted languages the S-rule keeps native", "unit": " ".join(keep), "diff_or_contribution": m1, "lo": lo1, "hi": hi1, "group_mean": None})
with open(OUT / "decomposition.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(OUT / "decomposition.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))

# figure: per-language routed − own, 3 students
img = canvas(1180, 520)
p = Panel(img, (70, 70, 1150, 440), (-0.7, len(L) - 0.3), (-6, 36), title="Where the routed gain comes from: routed − own per language (languages ordered by A)",
          xlabel="left of the dashed line: the 7 languages the rule routes to translated; right: 31 languages with identical (native) data in both arms", ylabel="routed − own (points)", yticks=[-5, 0, 5, 10, 15, 20, 25, 30, 35])
p.hline(0, INK2); p.vline(len(RER) - 0.5)
for i, l in enumerate(L):
    for k, st in enumerate(STUDENTS):
        x = i + (k - 1) * 0.24; g, lo, hi = fig[st][l]; p.err(x, lo, hi, SERIES[st])
for i, l in enumerate(L):
    for k, st in enumerate(STUDENTS):
        x = i + (k - 1) * 0.24; g, lo, hi = fig[st][l]; p.mark(x, g, SERIES[st], MARK[st], r=3, hollow=not (lo > 0 or hi < 0))
    p.text(i, -6, l, size=10, anchor="ma", color=INK, dy=6)
legend(img, 40, 16, [(s, SERIES[s], MARK[s]) for s in STUDENTS])
ImageDraw.Draw(img).text((290 * SS, 16 * SS), "filled: CI excludes 0 · hollow: CI includes 0 · bars: 95% paired bootstrap CI · seed 1", fill=INK, font=font(11), anchor="lm")
save(img, OUT / "decomposition.png")
