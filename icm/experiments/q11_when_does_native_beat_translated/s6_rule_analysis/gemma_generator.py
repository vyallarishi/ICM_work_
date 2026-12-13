"""Block 6. Gemma-generator view (25 core languages; students Qwen, Mistral; seed 1).
Repeats block 1 (boundary table) and block 4 (threshold sweep) with the Gemma record's own signals
(A_gemma, S_gemma, Gemma chain correctness) and the arms in gemma/results/. Shows per language how much A
overstates chain correctness for Gemma vs Qwen, which languages the frozen A-rule misrouted, and what the frozen
S thresholds would have done. Also re-derives the pooled two-generator S thresholds (s3_gemma_writer/pooled_thresholds.py inputs).
-> gemma_boundary.{csv,md}, gemma_sweep.csv, gemma_sweep.png, a_inflation.{md,png}"""
import csv
from .common import *

rng = np.random.default_rng(20261125)
agG = jl(N / "gemma/agreement_gemma.json"); agQ = jl(N / "hypotheses/agreement.json")["full66"]; covG = jl(N / "gemma/runs/coverage.json")
ch = jl(OUT / "chain_correctness.json"); fi = jl(FLOOR_INPUTS)
elang, epid = load_eval(F / "runs_core24/eval_pipeline.jsonl"); L = sorted(covG["route"], key=lambda l: agG[l]["A"])
assert all(abs(covG["A_gemma"][l] - agG[l]["A"]) < 1e-12 for l in L)
sig = {"A": {l: agG[l]["A"] for l in L}, "S": {l: agG[l]["S"] for l in L}, "corr": {l: ch["gemma"][l]["corr_pool"] for l in L}}
corr_arm = {l: covG["coverage"][l]["own_correct"] / covG["coverage"][l]["own_kept"] for l in L}
ST = {"Qwen": "Qwen3-14B-Base", "Mistral": "Mistral-Nemo-Base-2407"}; S_THR = {k: fi["s_thresholds"][v] for k, v in ST.items()}
arms = {st: strip(load_result(N / f"gemma/results/gemma_{v}_pipeline_s1.json", len(elang))) for st, v in ST.items()}
rows = []
for l in L:
    m = elang == l
    r = {"lang": l, "A_gemma": sig["A"][l], "A_margin": sig["A"][l] - TAU, "S_gemma": sig["S"][l], "corr_gemma": sig["corr"][l], "corr_gemma_train_arm": corr_arm[l],
         "usable_share_gemma": ch["gemma"][l]["usable_share"], "A_minus_corr_gemma": sig["A"][l] - sig["corr"][l], "S_minus_corr_gemma": sig["S"][l] - sig["corr"][l],
         "A_qwen": agQ[l]["A"], "S_qwen": agQ[l]["S"], "corr_qwen": ch["qwen"][l]["corr_pool"], "A_minus_corr_qwen": agQ[l]["A"] - ch["qwen"][l]["corr_pool"],
         "S_minus_corr_qwen": agQ[l]["S"] - ch["qwen"][l]["corr_pool"], "rule_A": "native" if covG["route"][l] == "gemma" else "translated"}
    for st in ST:
        a = arms[st]; g, lo, hi = paired_ci(a["gemma_own_unlabelled"][m] - a["translated"][m], rng); s_nat = sig["S"][l] >= S_THR[st]
        r.update({f"{st}_trans": 100 * a["translated"][m].mean(), f"{st}_own": 100 * a["gemma_own_unlabelled"][m].mean(), f"{st}_routed": 100 * a["gemma_routed"][m].mean(),
                  f"{st}_gold": 100 * a["gemma_gold_filtered"][m].mean(), f"{st}_gain": g, f"{st}_lo": lo, f"{st}_hi": hi, f"{st}_ci_excl0": lo > 0 or hi < 0,
                  f"{st}_oracle": "native" if g > 0 else "translated", f"{st}_A_right": (r["rule_A"] == "native") == (g > 0), f"{st}_A_cost": 0.0 if (r["rule_A"] == "native") == (g > 0) else abs(g),
                  f"{st}_S_margin": sig["S"][l] - S_THR[st], f"{st}_rule_S": "native" if s_nat else "translated", f"{st}_S_right": s_nat == (g > 0)})
    rows.append(r)
with open(OUT / "gemma_boundary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
g3 = lambda r, s: f"{f(r[f'{s}_gain'], 1)} [{f(r[f'{s}_lo'], 1)}, {f(r[f'{s}_hi'], 1)}]"
md = ["# Gemma-generator view: boundary table and sweep (25 core languages, seed 1)\n",
      "Sources: arms `gemma/results/gemma_{Qwen3-14B-Base,Mistral-Nemo-Base-2407}_pipeline_s1.json` (translated, gemma_own_unlabelled, gemma_routed, gemma_gold_filtered); eval rows "
      "`data/findings/runs_core24/eval_pipeline.jsonl`; A_gemma, S_gemma `gemma/agreement_gemma.json`; route `gemma/runs/coverage.json`; Gemma chain correctness "
      "`rule_analysis/chain_correctness.json` (corr_pool, record " + RECORD_GEMMA25.name + "); S thresholds `floor_inputs.json`. Gain = gemma_own − translated [95% paired bootstrap CI]. "
      "Rows sorted by A_gemma; all 25 languages including English (the pre-registered bars used the 24 non-English).\n",
      md_table(["lang", "A_gemma", "A−τ", "S_gemma", "S−0.847", "S−0.718", "corr_gemma", "rule(A)", "Qwen-student gain [CI]", "Mistral-student gain [CI]", "A-rule right Q/M", "A-cost Q/M", "S-rule right Q/M"],
               [[r["lang"], f(r["A_gemma"], 3, 0), f(r["A_margin"], 3), f(r["S_gemma"], 3, 0), f(r["Qwen_S_margin"], 3), f(r["Mistral_S_margin"], 3), f(r["corr_gemma"], 3, 0), r["rule_A"],
                 g3(r, "Qwen"), g3(r, "Mistral"), "/".join("ok" if r[f"{s}_A_right"] else "✗" for s in ST), "/".join(f(r[f"{s}_A_cost"], 1, 0) for s in ST),
                 "/".join("ok" if r[f"{s}_S_right"] else "✗" for s in ST)] for r in rows]), ""]
for st in ST:
    wrong = [r for r in rows if not r[f"{st}_A_right"]]
    md.append(f"- {st} student: translated wins in {sum(r[f'{st}_gain'] < 0 for r in rows)}/25, CI excludes zero in {sum(r[f'{st}_ci_excl0'] for r in rows)}/25; A-rule right {sum(r[f'{st}_A_right'] for r in rows)}/25, "
              f"misrouted: {' '.join(r['lang'] + ' (' + f(r[f'{st}_gain'], 1) + ')' for r in wrong)}; avoidable cost {sum(r[f'{st}_A_cost'] for r in rows) / 25:.2f} overall points (weight 1/25); "
              f"S-rule (threshold {S_THR[st]}) right {sum(r[f'{st}_S_right'] for r in rows)}/25; smallest S margin {max(r[f'{st}_S_margin'] for r in rows):+.4f} "
              f"({max(rows, key=lambda r: r[f'{st}_S_margin'])['lang']}).")
md.append("")

# sweep
SIGN = {"A": "A_gemma", "S": "S_gemma", "corr": "Gemma chain correctness"}; curves, tr, val = [], [], []
for st in ST:
    a = arms[st]; O = per_lang(a["gemma_own_unlabelled"], elang, L); T = per_lang(a["translated"], elang, L)
    ceiling = np.mean([max(O[l], T[l]) for l in L])
    for k in SIGN:
        x = sig[k]; u = sorted(set(x.values())); cs = [u[0] - 1e-3] + [(p + q) / 2 for p, q in zip(u, u[1:])] + [u[-1] + 1e-3]
        accs = [np.mean([O[l] if x[l] >= t else T[l] for l in L]) for t in cs]
        for t, v in zip(cs, accs):
            curves.append({"student": st, "signal": k, "threshold": t, "n_translated": sum(x[l] < t for l in L), "acc_equal_weight": v})
        fr = {"A": TAU, "S": S_THR[st]}.get(k); fa = np.mean([O[l] if x[l] >= fr else T[l] for l in L]) if fr else None
        within = [t for t, v in zip(cs, accs) if v >= max(accs) - 0.25]
        tr.append([st, SIGN[k], f"{cs[int(np.argmax(accs))]:.3f} ({sum(x[l] < cs[int(np.argmax(accs))] for l in L)} translated)", f"{max(accs):.2f}", f"{ceiling:.2f}",
                   f"{fr:.3f}" if fr else "–", f"{fa:.2f}" if fr else "–", f"{max(accs) - fa:.2f}" if fr else "–", f"≥ {min(within):.3f}", f"{spearman([O[l] - T[l] for l in L if l != 'en'], [x[l] for l in L if l != 'en']):+.2f}"])
    nat = {l: covG["route"][l] == "gemma" for l in L}; rec = a["translated"].copy()
    for l in L:
        if nat[l]: rec[elang == l] = a["gemma_own_unlabelled"][elang == l]
    g3l = [l for l in L if nat[l]]
    for name, mask in (("ALL", np.ones(len(elang), bool)), (f"{len(g3l)} Gemma-routed ({' '.join(g3l)})", np.isin(elang, g3l)), (f"{25 - len(g3l)} translated-routed", ~np.isin(elang, g3l))):
        dm, lo, hi = cluster_ci(a["gemma_routed"][mask] - rec[mask], epid[mask], rng)
        val.append([st, name, f"{100 * a['gemma_routed'][mask].mean():.2f}", f"{100 * rec[mask].mean():.2f}", f"{dm:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                    "%+.2f [%+.2f, %+.2f]" % cluster_ci(a["gemma_routed"][mask] - a["translated"][mask], epid[mask], rng)])
with open(OUT / "gemma_sweep.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(curves[0])); w.writeheader(); w.writerows(curves)
md += ["## Threshold sweep (recombined from the pure arms, equal weight over 25 languages)\n",
       md_table(["student", "signal", "best threshold", "best acc", "oracle ceiling", "frozen t", "acc at frozen", "best − frozen", "thresholds within 0.25 of best", "Spearman(gain, signal), 24 non-en"], tr), "",
       "Translated wins in every language for both students, so the best threshold on every signal is 'above the maximum' (all translated) and the oracle ceiling equals the translated arm.\n",
       "## Trained gemma_routed arm vs recombination\n",
       md_table(["student", "languages", "trained gemma_routed", "recombined", "trained − recombined [CI]", "trained gemma_routed − translated arm [CI]"], val), ""]

# A inflation
md2 = ["# How much A and S overstate chain correctness, Gemma record vs Qwen record (same 25 languages)\n",
       "Sources: `gemma/agreement_gemma.json`, `hypotheses/agreement.json` (full66; note its jury is 66 other languages, the Gemma record's jury is 24), "
       "`rule_analysis/chain_correctness.json` (corr_pool = expected correctness of one random usable chain per pool). Units: fractions.\n",
       md_table(["lang", "A_gemma", "corr_gemma", "A−corr (Gemma)", "S−corr (Gemma)", "A_qwen", "corr_qwen", "A−corr (Qwen)", "S−corr (Qwen)", "A-rule route (Gemma)", "Gemma usable-chain share"],
                [[r["lang"], f(r["A_gemma"], 3, 0), f(r["corr_gemma"], 3, 0), f(r["A_minus_corr_gemma"], 3), f(r["S_minus_corr_gemma"], 3), f(r["A_qwen"], 3, 0), f(r["corr_qwen"], 3, 0),
                  f(r["A_minus_corr_qwen"], 3), f(r["S_minus_corr_qwen"], 3), r["rule_A"], f(r["usable_share_gemma"], 2, 0)] for r in rows]), ""]
ne = [r for r in rows if r["lang"] != "en"]; mean = lambda k: np.mean([r[k] for r in ne])
A25 = {l: agQ[l].get("A_core25_jury") for l in L}
covQ0 = {l: v["correct"] / v["kept"] for l, v in jl(F / "results/arms_core24_coverage.json")["own_unlabelled"].items()}
md2 += [f"Means over the 24 non-English languages: Gemma A − corr {mean('A_minus_corr_gemma'):+.3f}, S − corr {mean('S_minus_corr_gemma'):+.3f}; Qwen A − corr {mean('A_minus_corr_qwen'):+.3f}, "
        f"S − corr {mean('S_minus_corr_qwen'):+.3f}. With the training-arm correctness from the coverage files instead (`gemma/runs/coverage.json`, `data/findings/results/arms_core24_coverage.json`; "
        f"the definition `s3_gemma_writer/pooled_thresholds.py` uses): Gemma A − corr {np.mean([r['A_gemma'] - r['corr_gemma_train_arm'] for r in ne]):+.3f}, S − corr {np.mean([r['S_gemma'] - r['corr_gemma_train_arm'] for r in ne]):+.3f}. "
        f"Qwen with its training-arm correctness: A − corr {np.mean([r['A_qwen'] - covQ0[r['lang']] for r in ne]):+.3f}, S − corr {np.mean([r['S_qwen'] - covQ0[r['lang']] for r in ne]):+.3f}. "
        f"Qwen A with a 25-language jury (`A_core25_jury`, same jury size as Gemma's): mean A − corr {np.mean([A25[r['lang']] - r['corr_qwen'] for r in ne]):+.3f}.",
        f"Range of A − corr: Gemma {min(r['A_minus_corr_gemma'] for r in ne):+.3f} to {max(r['A_minus_corr_gemma'] for r in ne):+.3f}; Qwen {min(r['A_minus_corr_qwen'] for r in ne):+.3f} to {max(r['A_minus_corr_qwen'] for r in ne):+.3f}. "
        f"Spearman(A, corr): Gemma {spearman([r['A_gemma'] for r in ne], [r['corr_gemma'] for r in ne]):+.2f}, Qwen {spearman([r['A_qwen'] for r in ne], [r['corr_qwen'] for r in ne]):+.2f}; "
        f"Spearman(S, corr): Gemma {spearman([r['S_gemma'] for r in ne], [r['corr_gemma'] for r in ne]):+.2f}, Qwen {spearman([r['S_qwen'] for r in ne], [r['corr_qwen'] for r in ne]):+.2f}.", "",
        "The three languages the A-rule sent to Gemma-written data: " + "; ".join(f"{r['lang']}: A {r['A_gemma']:.3f}, corr {r['corr_gemma']:.3f}, S {r['S_gemma']:.3f}" for r in rows if r["rule_A"] == "native") + ".", ""]

# pooled S threshold re-derivation (same inputs as s3_gemma_writer/pooled_thresholds.py: first floor evaluation, 37 non-English floor languages + 24 non-English Gemma languages)
md2.append("## Where the frozen S thresholds (0.847 / 0.718) come from: pooled two-generator sign fit\n"); tr = []
covQ = jl(F / "results/arms_core24_coverage.json")["own_unlabelled"]; covF = jl(N / "floor/runs/coverage.json")["extension_own_coverage"]
flang, _ = load_eval(N / "floor/runs/eval_floor.jsonl")
for st, v in ST.items():
    fl = strip(load_result(N / f"floor/results/floor_{v}_floor_s1.json", len(flang))); FL = [l for l in {**covQ, **covF} if l != "en"]
    P = [(agQ[l]["S"], 100 * (fl["own_unlabelled"][flang == l].mean() - fl["translated"][flang == l].mean()), "Q") for l in FL]
    P += [(agG[l]["S"], 100 * (arms[st]["gemma_own_unlabelled"][elang == l].mean() - arms[st]["translated"][elang == l].mean()), "G") for l in L if l != "en"]
    t, acc, tlo, thi = sign_threshold([p[0] for p in P], [p[1] for p in P])
    gmax = max(p[0] for p in P if p[2] == "G"); qbelow = sorted(p[0] for p in P if p[2] == "Q" and p[0] < thi + 0.05)
    tr.append([st, len(P), f"{t:.3f}", f"{tlo:.3f}–{thi:.3f}", f"{round(acc * len(P))}/{len(P)}", f"{gmax:.3f}", " ".join(f"{q:.3f}" for q in qbelow[:8])])
md2 += [md_table(["student", "pooled points", "pooled threshold (mean of tied candidates)", "tied candidates span", "sign accuracy", "highest Gemma-generator S", "lowest Qwen-generator S values"], tr), "",
        "Inputs as in `s3_gemma_writer/pooled_thresholds.py`: Qwen-generator gains from the first floor evaluation `floor/results/floor_<student>_floor_s1.json` (37 non-English languages), Gemma-generator gains "
        "from `gemma/results/` (24 non-English languages).", ""]
(OUT / "gemma_boundary.md").write_text("\n".join(md) + "\n", encoding="utf-8"); (OUT / "a_inflation.md").write_text("\n".join(md2) + "\n", encoding="utf-8")
print("\n".join(md[3:])); print("\n".join(md2[3:]))

# figures
img = canvas(1100, 560)
for j, (k, name) in enumerate((("A", "cross-lingual agreement A"), ("S", "self-consistency S"))):
    p = Panel(img, (70 + j * 530, 80, 70 + j * 530 + 470, 470), (0.15, 1.0), (0.15, 1.0), title=f"{name} vs chain correctness", xlabel="chain correctness (share of usable chains correct, pool mean)",
              ylabel=name.split()[-1] if j == 0 else name.split()[-1], xticks=[0.2, 0.4, 0.6, 0.8, 1.0], yticks=[0.2, 0.4, 0.6, 0.8, 1.0], xfmt="{:.1f}", yfmt="{:.1f}")
    p.line([0.15, 1.0], [0.15, 1.0], INK2, 1)
    if k == "A": p.hline(TAU, INK2); p.text(0.16, TAU, "τ = 0.830", size=10, dy=-13)
    for r in rows:
        p.mark(r["corr_qwen"], r[f"{k}_qwen"], SERIES4[0], "circle", r=4); p.mark(r["corr_gemma"], r[f"{k}_gemma"], SERIES4[1], "square", r=4)
    if k == "A":
        for r in rows:
            if r["lang"] == "vi": p.text(r["corr_gemma"], r["A_gemma"], "vi", size=10, dx=7, dy=-14, color=INK)
            if r["lang"] == "fr": p.text(r["corr_gemma"], r["A_gemma"], "da, lt, fr", size=10, dx=8, dy=-20, color=INK)
legend(img, 40, 16, [("Qwen record", SERIES4[0], "circle"), ("Gemma record", SERIES4[1], "square")])
ImageDraw.Draw(img).text((300 * SS, 16 * SS), "one point per core language (25) · diagonal: signal = correctness · labelled: languages the A-rule sent to Gemma data, and vi", fill=INK, font=font(11), anchor="lm")
save(img, OUT / "a_inflation.png")

img = canvas(1180, 520); xl = {"A": (0.57, 0.86), "S": (0.48, 0.73), "corr": (0.36, 0.67)}; xtk = {"A": [0.6, 0.7, 0.8], "S": [0.5, 0.6, 0.7], "corr": [0.4, 0.5, 0.6]}; short = {"A": "A_gemma", "S": "S_gemma", "corr": "Gemma chain correctness"}
for i, st in enumerate(ST):
    pts_all = [c for c in curves if c["student"] == st]; ylo = math.floor(min(c["acc_equal_weight"] for c in pts_all)) - 1; yhi = math.ceil(max(c["acc_equal_weight"] for c in pts_all)) + 1
    for j, k in enumerate(SIGN):
        p = Panel(img, (70 + j * 380, 70 + i * 225, 70 + j * 380 + 320, 70 + i * 225 + 140), xl[k], (ylo, yhi), title=f"{st} student · {short[k]}", xlabel=f"{SIGN[k]} threshold" if i == 1 else "",
                  ylabel="recombined accuracy (%)" if j == 0 else "", xticks=xtk[k], yticks=list(range(ylo, yhi + 1, 4)), xfmt="{:.2f}")
        pts = [c for c in pts_all if c["signal"] == k]; vals = sorted(sig[k].values()); xs, ys = [xl[k][0]], [pts[0]["acc_equal_weight"]]
        for v, c0, c1 in zip(vals, pts, pts[1:]):
            xs += [v, v]; ys += [c0["acc_equal_weight"], c1["acc_equal_weight"]]
        xs.append(xl[k][1]); ys.append(pts[-1]["acc_equal_weight"]); p.line(xs, ys, SERIES[st], 2)
        fr = {"A": TAU, "S": S_THR[st]}.get(k)
        if fr and xl[k][0] < fr < xl[k][1]: p.vline(fr, label=f"frozen {fr:.3f}")
        elif fr: p.text(xl[k][1], ylo, f"frozen {fr:.3f} is off-scale →", size=10, anchor="rd", dy=-4)
ImageDraw.Draw(img).text((40 * SS, 16 * SS), "Gemma-written data: recombined accuracy vs threshold (native where signal ≥ threshold). Left end = all Gemma-native, right end = all translated.", fill=INK, font=font(11), anchor="lm")
save(img, OUT / "gemma_sweep.png")
