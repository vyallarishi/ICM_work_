"""Stage 1 (CPU, seconds): the pre-registered H-bars on the 25-language runs (README.md has the bars). Needs
hypotheses/agreement.json (agreement.py) and arm_text_stats.json (arm_text_stats.py); read-only otherwise.

  gain(L)   accuracy(own_unlabelled) - accuracy(translated) in language L, seed means
  tau       the agreement threshold that best separates sign(gain) on the core 24 for the Qwen student (maximum sign
            accuracy; ties -> midpoint of the tied interval). Fitted here once, frozen for every later stage.
Sets: core 24 (in sample), the 23 languages only in the 37-language pilot (out of sample 1; q09 result files), the
42 extension languages never trained on (out of sample 2, transfer). Prints HOLDS / FAILS per bar.
-> hypotheses/HYPOTHESIS_RESULTS.md, hypothesis_results.json

    python -m icm.experiments.q11_when_does_native_beat_translated.s1_core25.score
"""
import glob
import json
import math
import statistics as st

from ....paths import RUN_DIR
from ..common import CORE_RESULTS, HYP, NVS, Report, language_selection, out_dir, sign_threshold, spearman, web_share

R = CORE_RESULTS
Q = RUN_DIR
AG = json.load(open(HYP / "agreement.json"))
sel = language_selection()
CORE = [l["code"] for v in sel["core"]["tiers"].values() for l in v["langs"]]
EXT = {l["code"]: l for v in sel["extension"]["per_tier"].values() for l in v}
HELD = [l for l in EXT if l not in CORE]
OLD = "af am ar az bg bn ceb cs de el en es eu fa fr hi id is it kk kn ko ky ml mr ms nl pl pt ru sw th tr uk ur vi zh-tw".split()
OLD_ONLY = [l for l in OLD if l not in CORE and l != "en"]
WEB = web_share(sel)
LEAK = json.load(open(NVS / "arm_text_stats.json"))["own_unlabelled"]
OUT_JS = {}
say = Report()


def arm_means(files):
    acc = {}
    for f in files:
        for k, v in json.load(open(f))["arms"].items():
            if k != "base":
                acc.setdefault(k.rsplit("_s", 1)[0], []).append(v["accuracy"])
    return {a: {l: st.mean(x[l] for x in xs if l in x) * 100 for l in xs[0]} for a, xs in acc.items()}


SETS = {
    "core24/Qwen": (arm_means(glob.glob(f"{R}/core24_Qwen3-14B-Base_pipeline_*.json")), CORE, "full66"),
    "core24/Mistral": (arm_means(glob.glob(f"{R}/core24_Mistral-Nemo-Base-2407_pipeline_*.json")), CORE, "full66"),
    "mgsm/Qwen": (arm_means(glob.glob(f"{R}/core24_Qwen3-14B-Base_mgsm_human_*.json")), CORE, "full66"),
    "mgsm/Mistral": (arm_means(glob.glob(f"{R}/core24_Mistral-Nemo-Base-2407_mgsm_human_*.json")), CORE, "full66"),
    "old23/Qwen": (arm_means([f"{R}/gold_results_Qwen3-14B-Base_pipeline37.json"]), OLD_ONLY, "full37"),
    "old23/Mistral": (arm_means([f"{Q}/q09_results_Mistral-Nemo-Base-2407.json"]), OLD_ONLY, "full37"),
    "old23/Gemma": (arm_means([f"{R}/gold_results_gemma-3-12b-pt-text_pipeline37.json"]), OLD_ONLY, "full37"),
    "held42/Qwen": (arm_means(glob.glob(f"{R}/core24_Qwen3-14B-Base_heldout_*.json")), HELD, "full66"),
    "held42/Mistral": (arm_means(glob.glob(f"{R}/core24_Mistral-Nemo-Base-2407_heldout_*.json")), HELD, "full66"),
    "old37/Qwen": (arm_means([f"{R}/gold_results_Qwen3-14B-Base_pipeline37.json"]), [l for l in OLD if l != "en"], "full37"),
    "old37/Gemma": (arm_means([f"{R}/gold_results_gemma-3-12b-pt-text_pipeline37.json"]), [l for l in OLD if l != "en"], "full37"),
}


def rows(name):
    m, langs, rec = SETS[name]
    L = [l for l in langs if l in m["translated"] and l in m["own_unlabelled"] and l in AG[rec]]
    return L, {l: m["own_unlabelled"][l] - m["translated"][l] for l in L}, {l: AG[rec][l]["A"] for l in L}, m


def main():
    say("# Hypothesis results (PREREG_native_vs_sft.md)\n")
    verdict = {}
    # H1a + threshold
    L, g, A, _ = rows("core24/Qwen"); Lm, gm, Am, _ = rows("core24/Mistral")
    rq, rm = spearman([g[l] for l in L], [A[l] for l in L]), spearman([gm[l] for l in Lm], [Am[l] for l in Lm])
    tau, acc = sign_threshold([(A[l], g[l]) for l in A])
    verdict["H1a"] = rq >= 0.5 and rm >= 0.5
    say(f"## H1a (in-sample): Spearman(gain, A) Qwen {rq:+.2f}, Mistral {rm:+.2f} -> {'HOLDS' if verdict['H1a'] else 'FAILS'}")
    say(f"Threshold τ fitted on core-24 Qwen: **{tau:.3f}** (sign accuracy {acc:.2f}). Translated wins in: "
        + ", ".join(f"{l} (A={A[l]:.3f}, gain {g[l]:+.1f})" for l in sorted(L, key=g.get) if g[l] < 0) + "\n")
    OUT_JS["tau"] = tau

    # H1b
    say("## H1b (out of sample 1: 23 old-only languages, A from full37, τ frozen)\n")
    say("| student | n | Spearman(gain, A) | languages with gain<0 (A) | all negatives below τ+0.02? |")
    say("|---|---|---|---|---|")
    ok_rho, ok_neg = 0, True
    for s in ("Qwen", "Mistral", "Gemma"):
        L, g, A, _ = rows(f"old23/{s}")
        rho = spearman([g[l] for l in L], [A[l] for l in L]); ok_rho += rho >= 0.5
        negs = [l for l in L if g[l] < 0]; below = all(A[l] < tau + 0.02 for l in negs); ok_neg &= below
        say(f"| {s} | {len(L)} | {rho:+.2f} | " + (", ".join(f"{l} ({A[l]:.3f}; {g[l]:+.1f})" for l in negs) or "none")
            + f" | {'yes' if below else 'NO'} |")
        OUT_JS[f"H1b_{s}"] = {"rho": rho, "negatives": {l: [A[l], g[l]] for l in negs}, "per_language": {l: [A[l], g[l]] for l in L}}
    verdict["H1b"] = ok_rho >= 2 and ok_neg
    say(f"\n**H1b: {'HOLDS' if verdict['H1b'] else 'FAILS'}** (rho ≥ 0.5 in {ok_rho}/3 students; negatives below τ: {ok_neg})\n")

    # H1c
    say("## H1c (out of sample 2: 42 held-out languages, transfer gain, A from full66)\n")
    say("| student | n | Spearman(gain, A) | negatives (A rank of 42, 1 = lowest) | all in bottom third? |")
    say("|---|---|---|---|---|")
    ok = True
    for s in ("Qwen", "Mistral"):
        L, g, A, _ = rows(f"held42/{s}")
        rho = spearman([g[l] for l in L], [A[l] for l in L])
        order = sorted(L, key=A.get); rk = {l: i + 1 for i, l in enumerate(order)}
        negs = [l for l in L if g[l] < 0]; bottom = all(rk[l] <= math.ceil(len(L) / 3) for l in negs)
        ok &= rho >= 0.5 and bottom
        say(f"| {s} | {len(L)} | {rho:+.2f} | " + (", ".join(f"{l} (#{rk[l]}; {g[l]:+.1f})" for l in negs) or "none") + f" | {'yes' if bottom else 'NO'} |")
        OUT_JS[f"H1c_{s}"] = {"rho": rho, "per_language": {l: [A[l], g[l]] for l in L}}
    verdict["H1c"] = ok
    say(f"\n**H1c: {'HOLDS' if ok else 'FAILS'}**\n")

    # H1d
    say("## H1d (descriptive): rank correlation of gain with A, S, log10 web share\n")
    say("| set | n | A | S | log web |"); say("|---|---|---|---|---|")
    for name in ("core24/Qwen", "core24/Mistral", "mgsm/Qwen", "mgsm/Mistral", "old23/Qwen", "old23/Mistral", "old23/Gemma", "held42/Qwen", "held42/Mistral"):
        L, g, A, _ = rows(name); rec = SETS[name][2]
        S = {l: AG[rec][l]["S"] for l in L}; W = {l: math.log10(WEB[l]) for l in L if l in WEB}
        Lw = [l for l in L if l in W]
        say(f"| {name} | {len(L)} | {spearman([g[l] for l in L], [A[l] for l in L]):+.2f} | {spearman([g[l] for l in L], [S[l] for l in L]):+.2f} | "
            f"{spearman([g[l] for l in Lw], [W[l] for l in Lw]):+.2f} |")

    # H2a / H2b
    say("\n## H2a: Spearman(correctness premium, A) ≤ −0.3 and Spearman(distribution premium, A) ≥ 0.5\n")
    say("| setting | n | rho(gold−own, A) | rho(own−trans, A) | passes |"); say("|---|---|---|---|---|")
    passes = 0; flips = {}
    for name in ("core24/Qwen", "core24/Mistral", "old37/Qwen", "old37/Gemma"):
        m, langs, rec = SETS[name]
        if "gold_filtered" not in m:
            say(f"| {name} | — | no gold arm | | |"); continue
        L = [l for l in langs if l in m["gold_filtered"] and l in AG[rec]]
        cp = {l: m["gold_filtered"][l] - m["own_unlabelled"][l] for l in L}; dp = {l: m["own_unlabelled"][l] - m["translated"][l] for l in L}
        A = {l: AG[rec][l]["A"] for l in L}
        r1, r2 = spearman([cp[l] for l in L], [A[l] for l in L]), spearman([dp[l] for l in L], [A[l] for l in L])
        p = r1 <= -0.3 and r2 >= 0.5; passes += p
        say(f"| {name} | {len(L)} | {r1:+.2f} | {r2:+.2f} | {'yes' if p else 'no'} |")
        q = len(L) // 4; order = sorted(L, key=A.get); bot, top = order[:q], order[-q:]
        flips[name] = {"bottom_q": (st.mean(cp[l] for l in bot), st.mean(dp[l] for l in bot), bot),
                       "top_q": (st.mean(cp[l] for l in top), st.mean(dp[l] for l in top), top)}
    verdict["H2a"] = passes >= 3
    say(f"\n**H2a: {'HOLDS' if verdict['H2a'] else 'FAILS'}** ({passes}/4 settings)\n")
    say("## H2b: Qwen student — bottom-A quartile: correctness premium > distribution premium; top quartile: reverse\n")
    say("| setting | bottom quartile (langs) | gold−own | own−trans | top quartile (langs) | gold−own | own−trans |"); say("|---|---|---|---|---|---|---|")
    ok = True
    for name in ("core24/Qwen", "old37/Qwen"):
        f = flips[name]; b, t = f["bottom_q"], f["top_q"]
        cond = b[0] > b[1] and t[1] > t[0]; ok &= cond
        say(f"| {name} | {' '.join(b[2])} | {b[0]:+.2f} | {b[1]:+.2f} | {' '.join(t[2])} | {t[0]:+.2f} | {t[1]:+.2f} |")
    verdict["H2b"] = ok
    say(f"\n**H2b: {'HOLDS' if ok else 'FAILS'}**\n")

    # H4
    say("## H4 (already observed): held-out transfer gain\n")
    ok = True
    for s in ("Qwen", "Mistral"):
        L, g, A, m = rows(f"held42/{s}")
        pos = sum(g[l] > 0 for l in L); allg = m["own_unlabelled"]["ALL"] - m["translated"]["ALL"]
        ok &= allg > 0 and pos >= 30
        say(f"- {s}: own − translated on 42 held-out = {allg:+.2f}; positive in {pos}/{len(L)} languages")
    verdict["H4"] = ok; say(f"\n**H4: {'HOLDS' if ok else 'FAILS'}**\n")

    # H7
    L, g, A, _ = rows("core24/Qwen"); Lm, gm, Am, _ = rows("core24/Mistral")
    lk = {l: LEAK[l]["en_leak"] for l in L if l in LEAK}
    r7q = spearman([g[l] for l in lk], [lk[l] for l in lk]); r7m = spearman([gm[l] for l in lk], [lk[l] for l in lk])
    say(f"## H7 (descriptive): Spearman(English-leak rate, gain) core-24: Qwen {r7q:+.2f}, Mistral {r7m:+.2f} (prediction ≤ −0.3)\n")

    say("## Decision rule")
    if verdict["H1b"] and verdict["H1c"]:
        say("H1b and H1c both HOLD → strong direction: the label-free rule is validated out of sample.")
    elif verdict["H1b"] or verdict["H1c"]:
        say("Exactly one of H1b / H1c holds → medium: reportable with the failing case as a limitation.")
    else:
        say("Neither H1b nor H1c holds → the native advantage is not predictable from agreement; drop the mechanism story.")
    say("\nVerdicts: " + ", ".join(f"{k} {'HOLDS' if v else 'FAILS'}" for k, v in verdict.items()))
    OUT_JS["verdicts"] = verdict
    say.write(out_dir(HYP) / "HYPOTHESIS_RESULTS.md")
    json.dump(OUT_JS, open(out_dir(HYP) / "hypothesis_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
