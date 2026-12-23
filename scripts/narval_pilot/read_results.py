"""Quick look at whatever is finished (python3 read_results.py). Means over languages, in points; no confidence intervals.
The registered verdicts come from score_floor50.py on Rorqual."""
import json, statistics as st
from pathlib import Path
P = Path(__file__).resolve().parent; R = P / "results"; ref = json.load(open(P / "reference.json")); info = json.load(open(P / "data/pilot_info.json"))
never = info["never16"]; all50 = info["order"][1:]; weak = ref["rerouted"]; strong = [l for l in all50 if l not in weak]
def acc(f): return {k: {l: 100 * x for l, x in v["accuracy"].items()} for k, v in json.load(open(f))["arms"].items()}
def m(a, ls): return st.mean(a[l] for l in ls)
for f in sorted(R.glob("*.json")):
    a = acc(f); print(f"\n== {f.stem}"); g = next((s for s in ref["base_rorqual"] if s in f.stem), None)
    if g and ("floor50" in f.stem):
        r = ref["base_rorqual"][g]; print(f"base model {a['base']['ALL']:.2f}; on Rorqual {100 * r['accuracy']:.2f} (answer cap there {r['cap']} tokens): should agree within about 1 point")
    if f.stem.startswith("pilot_"):
        S4, S16 = info["sets"]["4"][1:], info["sets"]["16"][1:]; rest = [l for l in all50 if l not in S16]
        G = {"English": ["en"], "never trained (16)": never, "trained only at 51 (35)": rest, "from 16 on (12)": [l for l in S16 if l not in S4], "from 4 on (3)": S4}
        print(f"{'run':<24}" + "".join(f"{n:>25}" for n in G))
        for k in a: print(f"{k:<24}" + "".join(f"{m(a[k], ls):>25.2f}" for ls in G.values()))
        continue
    for k in a: print(f"  {k:<26} {a[k]['ALL']:.2f}")
    groups = {"never-trained 16": never} if never[0] in a["base"] else {"all 50": all50, "43 stronger": strong, "7 weaker": weak}
    for x, y, t in (("own_m_s1", "nllb_own_m_s1", "A-B, written in the language - translated from the model's English"), ("nllb_own_m_s1", "nllb_gold_m_s1", "B-C, model - human, same translator"),
                    ("translated_m_s1", "nllb_gold_m_s1", "D-C, dataset translator - NLLB"), ("own_unlabelled_s1", "translated_s1", "rebuilt: model-written - translated")):
        if x in a and y in a: print(f"  {t}: " + "; ".join(f"{n} {m(a[x], ls) - m(a[y], ls):+.2f} ({sum(a[x][l] > a[y][l] for l in ls)}/{len(ls)})" for n, ls in groups.items()))
