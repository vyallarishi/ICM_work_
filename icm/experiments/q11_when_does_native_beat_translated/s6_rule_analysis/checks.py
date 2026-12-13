"""Input checks run before the analyses (read-only). -> checks.md"""
from .common import *
D = floor_data(); L = D["langs"]; lang = D["lang"]; out = ["# Input checks\n"]
cov = jl(N / SRC["coverage"]); fi = jl(FLOOR_INPUTS)
out.append(f"- Rule reproduces the stored route (`floor/runs/coverage.json`): {all((cov['A'][l] >= TAU) == (cov['route'][l] == 'own_unlabelled') for l in L)}; "
           f"translated: {' '.join(l for l in L if cov['route'][l] == 'translated')} ({sum(v == 'translated' for v in cov['route'].values())}), native: {sum(v != 'translated' for v in cov['route'].values())}.")
out.append("- A identical in `floor/runs/coverage.json`, `floor_inputs.json` and `hypotheses/agreement.json` (full66); S identical in `floor_inputs.json` and `agreement.json`: asserted in `common.floor_data()`.")
out.append(f"- τ as fitted (`hypotheses/hypothesis_results.json`): {jl(N / 'hypotheses/hypothesis_results.json')['tau']:.4f}; frozen value used everywhere: {cov['tau']}.")
for st, t in D["s_thr"].items():
    out.append(f"- S-rule {st} (threshold {t}) reproduces `floor_inputs.json` s_route: {all((D['sig']['S'][l] >= t) == (D['s_route'][st][l] == 'own_unlabelled') for l in L)}; translated: {' '.join(l for l in L if D['s_route'][st][l] == 'translated')}.")
out.append(f"- Eval rows `floor/runs/eval_floor.jsonl`: {len(lang)}; languages {len(L)}; languages without 1,317 rows: {', '.join(f'{l} {n}' for l, n in D['n'].items() if n != 1317) or 'none'}.")
for st in STUDENTS:
    d = jl(N / SRC[st]); mx = 0
    for k, v in d["arms"].items():
        c = np.array(v["correct"], float); mx = max([mx, abs(c.mean() - v["accuracy"]["ALL"])] + [abs(c[lang == l].mean() - v["accuracy"][l]) for l in L])
    out.append(f"- `{SRC[st]}`: per-item lists reproduce every stored per-language and ALL accuracy within {mx:.1e} (the files round to 4 decimals); arms: {', '.join(d['arms'])}.")
for st in ("Qwen", "Mistral"):
    a, e = D["arms"][st], D["eval1"][st]
    out.append(f"- {st}: same seed-1 adapters, first evaluation (`{SRC[st + '_eval1']}`) vs re-evaluation (`{SRC[st]}`): items scored differently "
               + ", ".join(f"{k} {int((a[k] != e[k]).sum())} ({100 * (a[k] != e[k]).mean():.1f}%)" for k in ("translated", "own_unlabelled", "routed"))
               + f"; ALL accuracy " + ", ".join(f"{k} {100 * e[k].mean():.2f} → {100 * a[k].mean():.2f}" for k in ("translated", "own_unlabelled", "routed"))
               + f"; largest per-language change in the gain own − translated: {max(abs(100 * ((a['own_unlabelled'][lang == l] - a['translated'][lang == l]).mean() - (e['own_unlabelled'][lang == l] - e['translated'][lang == l]).mean())) for l in L):.2f} points.")
ch = jl(OUT / "chain_correctness.json"); covQ = jl(F / "results/arms_core24_coverage.json")["own_unlabelled"]; covF = cov["extension_own_coverage"]
one = {l: v["correct"] / v["kept"] for l, v in {**covQ, **covF}.items()}; dif = {l: ch["qwen"][l]["corr_pool"] - one[l] for l in L}
out.append(f"- Chain correctness cache (`chain_correctness.json`, corr_pool) vs correctness of the actual native training arm (correct/kept in `arms_core24_coverage.json` and `floor/runs/coverage.json`): "
           f"mean difference {100 * np.mean(list(dif.values())):+.2f} points, largest {max(dif, key=lambda l: abs(dif[l]))} {100 * dif[max(dif, key=lambda l: abs(dif[l]))]:+.2f}; Spearman {spearman([ch['qwen'][l]['corr_pool'] for l in L], [one[l] for l in L]):.3f}.")
covG = jl(N / "gemma/runs/coverage.json")["coverage"]; difg = {l: ch["gemma"][l]["corr_pool"] - covG[l]["own_correct"] / covG[l]["own_kept"] for l in covG}
out.append(f"- Same for the Gemma record vs `gemma/runs/coverage.json`: mean difference {100 * np.mean(list(difg.values())):+.2f} points, largest {max(difg, key=lambda l: abs(difg[l]))} {100 * difg[max(difg, key=lambda l: abs(difg[l]))]:+.2f}. "
           f"Share of Gemma candidates that are usable (non-empty, not truncated, parsed answer): {100 * min(ch['gemma'][l]['usable_share'] for l in covG):.0f}%–{100 * max(ch['gemma'][l]['usable_share'] for l in covG):.0f}% "
           f"(Qwen record, 38 floor languages: {100 * min(ch['qwen'][l]['usable_share'] for l in L):.0f}%–{100 * max(ch['qwen'][l]['usable_share'] for l in L):.0f}%).")
out.append("- English has no `cc_pct` in `language_selection.json`; for the web-share signal it is always routed to native.")
(OUT / "checks.md").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out))
