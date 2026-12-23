"""The L1-L3 block of score_floor50.py (same loading, same paired bootstrap over problems, B=2000, seed 0), reading the Narval results. Writes nothing in the project."""
import json, statistics as st, sys
from pathlib import Path
import numpy as np
H = Path("/home/rvyalla/multilingual_icm/data/native_vs_sft/floor50"); R = Path("/scratch/rvyalla/narval_results/nllb"); F = Path("/scratch/rvyalla/fir_nllb/data")
cov = json.load(open(H / "runs/coverage50.json")); route = cov["route"]; LANGS = cov["languages"]; RER = cov["rerouted"]
OWN = [l for l in LANGS if route[l] == "own_unlabelled" and l != "en"]; allL = [l for l in LANGS if l != "en"]; B = 2000
out = []
def say(s=""): out.append(s); print(s)
def load(path, evalf):
    d = json.load(open(path)); rows = [json.loads(l) for l in open(evalf, encoding="utf-8")]; assert d["n_prompts"] == len(rows)
    pid = np.array([int(r["id"].rsplit("_", 1)[1]) for r in rows]); arms = {(k.rsplit("_s", 1)[0] if k != "base" else k): v for k, v in d["arms"].items()}
    return {k: {l: 100 * x for l, x in v["accuracy"].items()} for k, v in arms.items()}, {k: np.array(v["correct"], dtype=float) for k, v in arms.items()}, pid
def ci(a, b, pid, rng):
    diff = a - b; ids = np.unique(pid); idx = {p: np.flatnonzero(pid == p) for p in ids}
    per = np.array([diff[idx[p]].sum() for p in ids]); cnt = np.array([len(idx[p]) for p in ids]); boots = []
    for _ in range(B):
        s = rng.integers(0, len(ids), len(ids)); boots.append(per[s].sum() / cnt[s].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5]); return f"{100 * diff.mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"
stu = "gemma-3-12b-pt-text"; say(f"# NLLB 2x2, {stu}, seed 1 (all four arms trained on Rorqual, scored on Narval)\n")
PAIRS = (("L1", "own_m", "nllb_own_m"), ("L2", "nllb_own_m", "nllb_gold_m"), ("L3", "translated_m", "nllb_gold_m"), ("main", "own_m", "translated_m"))
for NL in ("nllbma", "nllbmb"):
    rng = np.random.default_rng(0); acc, C, pid = load(R / f"floor50_{stu}_{NL}_s1.json", F / "eval_floor50.jsonl")
    say(f"## 51 trained languages, scoring {NL} ({len(pid)} prompts, {len(np.unique(pid))} problems)"); say("| arm | ALL |"); say("|---|---|")
    for k in ("base", "own_m", "nllb_own_m", "translated_m", "nllb_gold_m"): say(f"| {k} | {acc[k]['ALL']:.2f} |")
    g = {l: acc["own_m"][l] - acc["nllb_own_m"][l] for l in LANGS}; n1 = sum(g[l] > 0 for l in OWN); d = acc["own_m"]["ALL"] - acc["nllb_own_m"]["ALL"]
    say(f"\n**L1** own_m - nllb_own_m {ci(C['own_m'], C['nllb_own_m'], pid, rng)} (bar >= +0.5) and positive in {n1}/{len(OWN)} non-English own-routed languages (bar >= 35) -> {'HOLDS' if d >= 0.5 and n1 >= 35 else 'FAILS'}")
    say(f"**L2** nllb_own_m - nllb_gold_m {ci(C['nllb_own_m'], C['nllb_gold_m'], pid, rng)} (author, one translator)")
    say(f"**L3** translated_m - nllb_gold_m {ci(C['translated_m'], C['nllb_gold_m'], pid, rng)} (translator, same human solutions)")
    say(f"own_m - translated_m {ci(C['own_m'], C['translated_m'], pid, rng)} (main comparison, matched rows)")
    m = lambda x, y, ls: st.mean(acc[x][l] - acc[y][l] for l in ls); say("\nmean over languages | all 50 | 43 own-routed | 7 rerouted | positive in (of 50) |"); say("|---|---|---|---|---|")
    for nm, x, y in PAIRS: say(f"| {nm} {x} - {y} | {m(x, y, allL):+.2f} | {m(x, y, OWN):+.2f} | {m(x, y, RER):+.2f} | {sum(acc[x][l] > acc[y][l] for l in allL)} |")
    say("English: " + ", ".join(f"{k} {acc[k]['en']:.2f}" for k in ("own_m", "nllb_own_m", "translated_m", "nllb_gold_m")))
    if NL == "nllbma":
        say("per-language own_m - nllb_own_m: " + ", ".join(f"{l} {g[l]:+.1f}" for l in sorted(allL, key=g.get)))
        g2 = {l: acc["nllb_own_m"][l] - acc["nllb_gold_m"][l] for l in allL}; say("per-language nllb_own_m - nllb_gold_m: min " + f"{min(g2.values()):+.1f}, max {max(g2.values()):+.1f}")
    say()
rng = np.random.default_rng(0); acc, C, pid = load(R / f"never16_{stu}_nllbm_s1.json", F / "eval_never16.jsonl"); nv = [l for l in acc["base"] if l not in ("ALL", "high", "mid", "low")]
say(f"## 16 never-trained languages ({len(pid)} prompts): {' '.join(sorted(nv))}"); say("| arm | ALL |"); say("|---|---|")
for k in ("base", "own_m", "nllb_own_m", "translated_m", "nllb_gold_m"): say(f"| {k} | {acc[k]['ALL']:.2f} |")
say()
for nm, x, y in PAIRS: say(f"{nm} {x} - {y} {ci(C[x], C[y], pid, rng)}; positive in {sum(acc[x][l] > acc[y][l] for l in nv)}/{len(nv)} languages")
Path("/scratch/rvyalla/narval_results/NLLB_Gemma_verdicts.md").write_text("\n".join(out) + "\n", encoding="utf-8")