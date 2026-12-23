import json, statistics as st
import numpy as np
from pathlib import Path
R = Path("/scratch/rvyalla/narval_results"); P = Path("/scratch/rvyalla/narval_pilot"); B = 2000
out = []
def say(s=""): out.append(s); print(s)
def load(path, evalf):
    d = json.load(open(path)); rows = [json.loads(l) for l in open(evalf, encoding="utf-8")]; assert d["n_prompts"] == len(rows)
    pid = np.array([int(r["id"].rsplit("_", 1)[1]) for r in rows]); lang = np.array([r["lang"] for r in rows])
    return {k: np.array(v["correct"], dtype=float) for k, v in d["arms"].items()}, {k: {l: 100 * x for l, x in v["accuracy"].items()} for k, v in d["arms"].items()}, pid, lang
def ci(diff, pid, rng):
    ids = np.unique(pid); idx = {p: np.flatnonzero(pid == p) for p in ids}
    per = np.array([diff[idx[p]].sum() for p in ids]); cnt = np.array([len(idx[p]) for p in ids]); boots = []
    for _ in range(B):
        s = rng.integers(0, len(ids), len(ids)); boots.append(per[s].sum() / cnt[s].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5]); return f"{100 * diff.mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"
# ---------- pilot
info = json.load(open(P / "data/pilot_info.json")); ref = json.load(open(P / "reference.json")); never = info["never16"]; weak = ref["rerouted"]
E = P / "data/eval_pilot.jsonl"; Co, Ao, pid, lang = load(R / "pilot/pilot_Mistral-Nemo-Base-2407_own_s1.json", E); Cn, An, pid2, _ = load(R / "pilot/pilot_Mistral-Nemo-Base-2407_nllb_s1.json", E); assert (pid == pid2).all()
say("# Pilot, Mistral, seed 1: 7,470 problems, each used once (equal variety in every arm); 400 test problems x 67 languages"); say(f"base: {Ao['base']['ALL']:.2f} (own job), {An['base']['ALL']:.2f} (nllb job)\n")
say("| languages in training | A own_m | B nllb_own_m | C nllb_gold_m | D translated_m | A-B all 67 | A-B trained non-English, strong | A-B trained, weak | A-B never-trained 16 | B-C all 67 |"); say("|---|---|---|---|---|---|---|---|---|---|")
rng = np.random.default_rng(0)
for k in ("01", "04", "16", "51"):
    a, b, c, d = Co[f"k{k}_own_m_s1"], Cn[f"k{k}_nllb_own_m_s1"], Cn[f"k{k}_nllb_gold_m_s1"], Co[f"k{k}_translated_m_s1"]; tr = [l for l in info["sets"][str(int(k))] if l != "en"]
    def g(ls):
        m = np.isin(lang, ls); return ci((a - b)[m], pid[m], rng) + f" ({len(ls)})" if m.any() else "-"
    say(f"| {int(k)} | {100*a.mean():.2f} | {100*b.mean():.2f} | {100*c.mean():.2f} | {100*d.mean():.2f} | {ci(a - b, pid, rng)} | {g([l for l in tr if l not in weak])} | {g([l for l in tr if l in weak])} | {g(never)} | {ci(b - c, pid, rng)} |")
say("\nWith 1 language (English) the A and B training files are identical, so that row's A-B is run-to-run noise.")
k = "51"; a, b = Ao["k51_own_m_s1"], An["k51_nllb_own_m_s1"]; tr = [l for l in info["sets"]["51"] if l != "en"]; dd = {l: a[l] - b[l] for l in tr}
say(f"At 51 languages, A-B positive in {sum(dd[l] > 0 for l in tr if l not in weak)}/{sum(l not in weak for l in tr)} strong trained languages; English {a['en'] - b['en']:+.2f}")
# ---------- Mistral v2
F = Path("/scratch/rvyalla/fir_nllb/data"); H = Path("/home/rvyalla/multilingual_icm/data/native_vs_sft/floor50"); cov = json.load(open(H / "runs/coverage50.json")); LANGS = [l for l in cov["languages"] if l != "en"]; RER = cov["rerouted"]
say("\n# Mistral cleaned rerun (v2), seed 1, 51 languages"); stu = "Mistral-Nemo-Base-2407"
for run in ("mainv2a", "mainv2b"):
    C, A, pid, lang = load(R / f"nllb/floor50_{stu}_{run}_s1.json", F / "eval_floor50.jsonl"); rng = np.random.default_rng(0)
    say(f"## {run}: " + ", ".join(f"{k} {v['ALL']:.2f}" for k, v in A.items()))
    for p in (("", "v2"), ("v1_", "first round, rescored in the same job")):
        t, o, r = (p[0] + x + "_s1" for x in ("translated", "own_unlabelled", "routed"))
        if o not in C: continue
        w = sum(A[o][l] > A[t][l] for l in LANGS); best = st.mean(max(A[o][l], A[t][l]) for l in LANGS + ["en"])
        say(f"{p[1]}: model-written - human {ci(C[o] - C[t], pid, rng)}, positive in {w}/50 languages; mixed - model-written {ci(C[r] - C[o], pid, rng)}; mixed - human {ci(C[r] - C[t], pid, rng)}; on the 7 weak languages mixed - model-written {st.mean(A[r][l] - A[o][l] for l in RER):+.2f}; per-language best {best:.2f}")
C, A, pid, lang = load(R / f"nllb/floor50_{stu}_mgsmv2_s1.json", F / "eval_mgsm_human.jsonl"); say("## MGSM (human-translated test set): " + ", ".join(f"{k} {v['ALL']:.2f}" for k, v in A.items()))
Path("/scratch/rvyalla/narval_results/Pilot_and_Mistral_v2_verdicts.md").write_text("\n".join(out) + "\n", encoding="utf-8")
