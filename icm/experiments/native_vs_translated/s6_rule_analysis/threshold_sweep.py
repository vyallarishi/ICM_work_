"""Block 4. Threshold sweep. For each student and each signal (A, S, Qwen chain correctness, log10 web share):
RECOMBINED routed accuracy as a function of the threshold t (native where signal >= t, translated otherwise;
per-language accuracy of the chosen pure arm; equal weight per language, and prompt-weighted).
Reports the curve, the best threshold, the accuracy at the frozen threshold, the flatness (range of t within
0.25 points of the best), the oracle ceiling; validates recombination against the trained routed / oracle arms;
leave-one-language-out (LOLO) threshold fitting for an out-of-sample sign accuracy and routed accuracy.
English has no web share in language_selection.json: for the web signal it is always routed to native.
-> sweep_curves.csv, sweep_summary.{json,md}, sweep.png"""
import csv
from .common import *

rng = np.random.default_rng(20261122)
D = floor_data(); L = D["langs"]; lang, pid = D["lang"], D["pid"]; NL = len(L); NT = len(lang)
SIG = {"A": "cross-lingual agreement A", "S": "self-consistency S", "corr": "Qwen chain correctness", "logweb": "log10 web share"}
sigv = {k: {l: (v if v is not None else float("inf")) for l, v in D["sig"][k].items()} for k in SIG}
FROZEN = {st: {"A": TAU, "S": D["s_thr"][st]} for st in STUDENTS}
# GEMMA_READING.md point 3: pooled crossover 'about 79% correct for the Qwen student and 69% for Mistral' (post hoc, never frozen as a rule)
POSTHOC_CORR = {"Qwen": 0.79, "Mistral": 0.69}


def cands(x):
    u = sorted(set(v for v in x.values() if v != float("inf")))
    return [u[0] - 1e-3] + [(a + b) / 2 for a, b in zip(u, u[1:])] + [u[-1] + 1e-3]


def acc_at(t, x, O, T, w, langs):
    return sum(w[l] * (O[l] if x[l] >= t else T[l]) for l in langs) / sum(w[l] for l in langs)


def best_t(x, gain_or_OT, langs, objective, w=None):
    cs = cands({l: x[l] for l in langs}); sc = []
    for t in cs:
        if objective == "sign":
            sc.append(sum((gain_or_OT[l] > 0) == (x[l] >= t) for l in langs) / len(langs))
        else:
            O, T = gain_or_OT; sc.append(acc_at(t, x, O, T, w, langs))
    m = max(sc); tied = [t for t, s in zip(cs, sc) if s >= m - 1e-9]
    return float(np.mean(tied)), m, min(tied), max(tied)


curves, summ, md_rows, lolo_rows, val_rows, as_rows = [], {}, [], [], [], []
for st in STUDENTS:
    O, T = D["acc"][st]["own_unlabelled"], D["acc"][st]["translated"]; gain = {l: O[l] - T[l] for l in L}
    w_eq = {l: 1.0 for l in L}; w_n = {l: D["n"][l] for l in L}
    ceiling = np.mean([max(O[l], T[l]) for l in L]); summ[st] = {"all_native": np.mean([O[l] for l in L]), "all_translated": np.mean([T[l] for l in L]), "oracle_ceiling": ceiling,
                                                                 "oracle_ceiling_prompt_weighted": sum(w_n[l] * max(O[l], T[l]) for l in L) / NT}
    for k in SIG:
        x = sigv[k]; cs = cands(x)
        accs = [acc_at(t, x, O, T, w_eq, L) for t in cs]; accs_n = [acc_at(t, x, O, T, w_n, L) for t in cs]
        signs = [sum((gain[l] > 0) == (x[l] >= t) for l in L) for t in cs]
        for t, a, an, s in zip(cs, accs, accs_n, signs):
            curves.append({"student": st, "signal": k, "threshold": t, "n_translated": sum(x[l] < t for l in L), "acc_equal_weight": a, "acc_prompt_weighted": an, "sign_correct": s})
        tb, m, tlo, thi = best_t(x, (O, T), L, "acc", w_eq)
        ok = [t for t, a in zip(cs, accs) if a >= m - 0.25]
        # contiguous run of candidate thresholds around the best that stay within 0.25
        i0 = int(np.argmax(accs)); i = j = i0
        while i > 0 and accs[i - 1] >= m - 0.25: i -= 1
        while j < len(cs) - 1 and accs[j + 1] >= m - 0.25: j += 1
        ts, sacc, slo, shi = best_t(x, gain, L, "sign")
        fr = FROZEN[st].get(k); ph = POSTHOC_CORR.get(st) if k == "corr" else None
        s = {"best_t": tb, "best_t_interval": [tlo, thi], "best_acc": m, "best_n_translated": sum(x[l] < tb for l in L),
             "flat_interval": [cs[i], cs[j]], "flat_n_translated_range": [sum(x[l] < cs[i] for l in L), sum(x[l] < cs[j] for l in L)],
             "frozen_t": fr, "frozen_acc": acc_at(fr, x, O, T, w_eq, L) if fr else None, "frozen_acc_prompt": acc_at(fr, x, O, T, w_n, L) if fr else None,
             "frozen_sign": sum((gain[l] > 0) == (x[l] >= fr) for l in L) if fr else None,
             "posthoc_t": ph, "posthoc_acc": acc_at(ph, x, O, T, w_eq, L) if ph else None,
             "sign_best_t": ts, "sign_best_interval": [slo, shi], "sign_best": round(sacc * NL), "spearman_gain": spearman([gain[l] for l in L if l != "en"], [x[l] for l in L if l != "en"])}
        # leave-one-language-out
        hit_s = hit_a = 0; got_s = got_a = 0.0
        for h in L:
            rest = [l for l in L if l != h]
            t1 = best_t(x, gain, rest, "sign")[0]; t2 = best_t(x, (O, T), rest, "acc", w_eq)[0]
            hit_s += (gain[h] > 0) == (x[h] >= t1); hit_a += (gain[h] > 0) == (x[h] >= t2)
            got_s += (O[h] if x[h] >= t1 else T[h]) / NL; got_a += (O[h] if x[h] >= t2 else T[h]) / NL
        s.update({"lolo_sign_fit_sign_correct": int(hit_s), "lolo_sign_fit_acc": got_s, "lolo_acc_fit_sign_correct": int(hit_a), "lolo_acc_fit_acc": got_a})
        summ[st][k] = s
        md_rows.append([st, k, f"{tb:.3f} [{tlo:.3f}, {thi:.3f}]", s["best_n_translated"], f"{m:.2f}", f"{ceiling - m:.2f}",
                        f"{fr:.3f}" if fr else "–", f"{s['frozen_acc']:.2f}" if fr else "–", f"{m - s['frozen_acc']:.2f}" if fr else "–", f"{s['frozen_sign']}/38" if fr else "–",
                        f"[{cs[i]:.3f}, {cs[j]:.3f}] ({s['flat_n_translated_range'][0]}–{s['flat_n_translated_range'][1]} lang. translated)", f"{s['spearman_gain']:+.2f}"])
        lolo_rows.append([st, k, f"{s['sign_best']}/38 at {ts:.3f} [{slo:.3f}, {shi:.3f}]", f"{hit_s}/38", f"{got_s:.2f}", f"{hit_a}/38", f"{got_a:.2f}", f"{ceiling - got_a:.2f}"])
    # validation of the recombination against trained arms
    a = D["arms"][st]; nat = {l: D["route"][l] == "own_unlabelled" for l in L}
    rec = recombine(a, lang, nat); rer = [l for l in L if not nat[l]]; own = [l for l in L if nat[l]]
    for name, mask in (("ALL (prompt-weighted)", np.ones(NT, bool)), ("7 translated-routed", np.isin(lang, rer)), ("31 own-routed", np.isin(lang, own))):
        dm, lo, hi = cluster_ci(a["routed"][mask] - rec[mask], pid[mask], rng)
        val_rows.append([st, "trained routed − recombined A-rule", name, f"{100 * a['routed'][mask].mean():.2f}", f"{100 * rec[mask].mean():.2f}", f"{dm:+.2f} [{lo:+.2f}, {hi:+.2f}]"])
    snat = {l: D["s_route"][st][l] == "own_unlabelled" for l in L}; rec_s = recombine(a, lang, snat)
    dm, lo, hi = cluster_ci_langmean(rec_s - rec, pid, lang, L, rng)
    as_rows.append([st, f"{100 * np.mean([rec_s[lang == l].mean() for l in L]):.2f}", f"{100 * np.mean([rec[lang == l].mean() for l in L]):.2f}", f"{dm:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                    " ".join(l for l in L if snat[l] != nat[l])])
    if "oracle" in a:
        onat = {l: D["oracle_route"][st][l] == "own_unlabelled" for l in L}; rec_o = recombine(a, lang, onat)
        dm, lo, hi = cluster_ci(a["oracle"] - rec_o, pid, rng)
        val_rows.append([st, "trained oracle arm − recombined (same route)", "ALL (prompt-weighted)", f"{100 * a['oracle'].mean():.2f}", f"{100 * rec_o.mean():.2f}", f"{dm:+.2f} [{lo:+.2f}, {hi:+.2f}]"])
        diff = [l for l in L if onat[l] != nat[l]]; mask = np.isin(lang, diff)
        dm, lo, hi = cluster_ci(a["oracle"][mask] - rec_o[mask], pid[mask], rng)
        val_rows.append([st, "trained oracle arm − recombined (same route)", f"{len(diff)} languages routed differently from the A-rule", f"{100 * a['oracle'][mask].mean():.2f}", f"{100 * rec_o[mask].mean():.2f}", f"{dm:+.2f} [{lo:+.2f}, {hi:+.2f}]"])

with open(OUT / "sweep_curves.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(curves[0])); w.writeheader(); w.writerows(curves)
json.dump(summ, open(OUT / "sweep_summary.json", "w"), indent=1, default=float)
md = ["# Threshold sweep: recombined routed accuracy by signal and threshold (38 languages, seed 1)\n",
      "Sources: pure arms `fir_round3/results/ctrl_{Qwen3-14B-Base,Mistral-Nemo-Base-2407}_floor_s1.json`, `fir_round3/results/floor_gemma-3-12b-pt-text_floor_s1.json`; signals as in "
      "`boundary_floor38.md`. Accuracies are equal-weight means over the 38 languages (prompt-weighted values differ only through km's 1,316 rows; both are in `sweep_curves.csv`). "
      "Candidate thresholds are the midpoints between consecutive signal values, plus all-native and all-translated. 'Best' is fitted on the same 38 test results it is scored on.\n",
      "## Reference levels\n",
      md_table(["student", "all translated", "all native", "oracle ceiling (per-language test winner)"], [[st, f"{summ[st]['all_translated']:.2f}", f"{summ[st]['all_native']:.2f}", f"{summ[st]['oracle_ceiling']:.2f}"] for st in STUDENTS]), "",
      "## Best threshold, frozen threshold, flatness\n",
      md_table(["student", "signal", "best t [tied range]", "# translated at best", "best acc", "ceiling − best", "frozen t", "acc at frozen", "best − frozen", "sign acc at frozen", "t range within 0.25 of best", "Spearman(gain, signal), 37 non-en"], md_rows), "",
      "Post hoc correctness crossover from `gemma/GEMMA_READING.md` (0.79 Qwen student, 0.69 Mistral; never frozen as a rule): recombined accuracy "
      + "; ".join(f"{st} {summ[st]['corr']['posthoc_acc']:.2f} at {POSTHOC_CORR[st]}" for st in POSTHOC_CORR) + ".\n",
      "## Frozen S-rule vs frozen A-rule (both recombined from the pure arms)\n",
      md_table(["student", "S-rule", "A-rule", "S − A [95% CI, problem-clustered, equal weight per language]", "languages the two rules route differently"], as_rows), "",
      "## Sign accuracy: in-sample best and leave-one-language-out\n",
      md_table(["student", "signal", "in-sample best sign accuracy at t [tied range]", "LOLO sign acc (threshold fitted for sign)", "LOLO routed acc (sign-fitted)", "LOLO sign acc (threshold fitted for accuracy)", "LOLO routed acc (accuracy-fitted)", "ceiling − LOLO acc"], lolo_rows), "",
      "LOLO: for each language, the threshold is fitted on the other 37 (ties → mean of the tied candidates) and applied to the held-out language.\n",
      "## Is recombination a fair stand-in for training a routed model?\n",
      md_table(["student", "comparison", "languages", "trained arm", "recombined", "difference [95% CI, problem-clustered]"], val_rows), ""]
(OUT / "sweep_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md[4:]))

# ---------- figure: 4 signals x 3 students ----------
W, H = 1260, 1080; img = canvas(W, H); xl = {"A": (0.46, 0.98), "S": (0.60, 0.97), "corr": (0.38, 0.95), "logweb": (-2.9, 0.95)}
xt = {"A": [0.5, 0.6, 0.7, 0.8, 0.9], "S": [0.65, 0.75, 0.85, 0.95], "corr": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "logweb": [-2, -1, 0]}
for ci_, st in enumerate(STUDENTS):
    ref = summ[st]; ylo = math.floor(min(ref["all_translated"], ref["all_native"]) - 2); yhi = math.ceil(ref["oracle_ceiling"] + 1)
    for ri, k in enumerate(SIG):
        box = (70 + ci_ * 400, 70 + ri * 255, 70 + ci_ * 400 + 350, 70 + ri * 255 + 160)
        p = Panel(img, box, xl[k], (ylo, yhi), title=f"{st} student · threshold on {k}" , xlabel=SIG[k] + " threshold", ylabel="recombined accuracy (%)" if ci_ == 0 else "",
                  xticks=xt[k], yticks=list(range(ylo, yhi + 1, 2)), xfmt="{:.2f}" if k != "logweb" else "{:g}")
        p.hline(ref["oracle_ceiling"], "#52514e"); p.text(xl[k][0], ref["oracle_ceiling"], "oracle", size=9, dx=3, dy=-12)
        pts = [c for c in curves if c["student"] == st and c["signal"] == k]; xs, ys = [xl[k][0]], [pts[0]["acc_equal_weight"]]
        vals = sorted(v for v in sigv[k].values() if v != float("inf"))
        for v, c0, c1 in zip(vals, pts, pts[1:]):   # accuracy steps exactly at each language's signal value
            xs += [v, v]; ys += [c0["acc_equal_weight"], c1["acc_equal_weight"]]
        xs.append(xl[k][1]); ys.append(pts[-1]["acc_equal_weight"]); p.line(xs, ys, SERIES[st], 2)
        fr = FROZEN[st].get(k)
        if fr:
            p.vline(fr, label=f"frozen {fr:.3f}")
ImageDraw.Draw(img).text((40 * SS, 16 * SS), "Recombined routed accuracy vs threshold (native where signal ≥ threshold). Left end = all native, right end = all translated (web: English always native). "
                         "Grey line = oracle ceiling; dashed = frozen threshold.", fill=INK, font=font(11), anchor="lm")
save(img, OUT / "sweep.png")
