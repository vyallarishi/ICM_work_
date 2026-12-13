"""Block 2. Band classification and the 'how each language moved around the boundary' picture.
clear    = the gain CI (95%, paired bootstrap, floor set, seed 1) excludes zero for all three students
boundary = otherwise.   near_tau = |A - 0.830| <= 0.03.
For every language also: sign of the gain per student; the same adapters' first evaluation (Oct 24) for Qwen and
Mistral; the two seeds of the core-24 trainings (core languages, core test); the transfer gain on the held-out
test for the 13 extension languages (models trained on core-24 only: a different quantity, shown for context).
Reads boundary_floor38.csv and boundary_core24_heldout.csv (script 01). -> bands.{csv,md}, boundary_dotplot.png,
boundary_dotplot_zoom.png"""
import csv
from .common import *

def num(r):
    out = {}
    for k, v in r.items():
        try: out[k] = float(v)
        except ValueError: out[k] = {"True": True, "False": False}.get(v, v)
    return out
R = [num(r) for r in csv.DictReader(open(OUT / "boundary_floor38.csv"))]
R2 = [num(r) for r in csv.DictReader(open(OUT / "boundary_core24_heldout.csv"))]
core = {r["lang"]: r for r in R2 if r["set"] == "core24"}; held = {r["lang"]: r for r in R2 if r["set"] == "heldout42"}
ST = list(STUDENTS); sg = lambda x: "+" if x > 0 else "−" if x < 0 else "0"
rows = []
for r in R:
    l = r["lang"]; n_sig = sum(r[f"{s}_ci_excl0"] for s in ST)
    signs = [sg(r[f"{s}_gain"]) for s in ST]
    o = {"lang": l, "group": r["group"], "A": r["A"], "A_margin": r["A_margin"], "near_tau": abs(r["A_margin"]) <= 0.03,
         "band": "clear" if n_sig == 3 else "boundary", "n_students_ci_excl0": n_sig,
         "who_inconclusive": "".join(s[0] for s in ST if not r[f"{s}_ci_excl0"]),
         "signs_QMG": "".join(signs), "students_disagree_sign": len(set(signs)) > 1,
         **{f"{s}_gain": r[f"{s}_gain"] for s in ST}, **{f"{s}_lo": r[f"{s}_lo"] for s in ST}, **{f"{s}_hi": r[f"{s}_hi"] for s in ST},
         "Qwen_gain_eval1": r["Qwen_gain_eval1"], "Mistral_gain_eval1": r["Mistral_gain_eval1"],
         "Qwen_reeval_flip": sg(r["Qwen_gain"]) != sg(r["Qwen_gain_eval1"]), "Mistral_reeval_flip": sg(r["Mistral_gain"]) != sg(r["Mistral_gain_eval1"])}
    for s in ("Qwen", "Mistral"):
        if l in core:
            c = core[l]
            o.update({f"{s}_core24_s1": c[f"{s}_gain_s1"], f"{s}_core24_s2": c[f"{s}_gain_s2"], f"{s}_core24_mean": c[f"{s}_gain"],
                      f"{s}_core24_seed_flip": not c[f"{s}_seed_sign_agree"], f"{s}_floor_vs_core24_flip": sg(r[f"{s}_gain"]) != sg(c[f"{s}_gain"])})
        if l in held:
            h = held[l]; o.update({f"{s}_heldout_transfer": h[f"{s}_gain"], f"{s}_heldout_s1": h[f"{s}_gain_s1"], f"{s}_heldout_s2": h[f"{s}_gain_s2"]})
    rows.append(o)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(OUT / "bands.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

bd = [r for r in rows if r["band"] == "boundary"]; cl = [r for r in rows if r["band"] == "clear"]
md = ["# Bands: which languages are genuinely near the boundary\n",
      "Source: `rule_analysis/boundary_floor38.csv`, `rule_analysis/boundary_core24_heldout.csv` (built by `boundary_table.py` from the result files listed there).\n",
      f"- **clear** (gain CI excludes zero for all three students): {len(cl)} languages — negative for all: {' '.join(r['lang'] for r in cl if r['signs_QMG'] == '−−−') or 'none'}; "
      f"positive for all: {' '.join(r['lang'] for r in cl if r['signs_QMG'] == '+++')}; mixed sign but each significant: {' '.join(r['lang'] for r in cl if len(set(r['signs_QMG'])) > 1) or 'none'}",
      f"- **boundary** (at least one student's CI includes zero): {len(bd)} languages — {' '.join(r['lang'] for r in bd)}",
      f"- |A − 0.830| ≤ 0.03: {' '.join(r['lang'] for r in rows if r['near_tau'])}; of these boundary: {' '.join(r['lang'] for r in rows if r['near_tau'] and r['band'] == 'boundary')}; "
      f"boundary languages outside that window: {' '.join(r['lang'] + ' (' + f(r['A_margin'], 3) + ')' for r in bd if not r['near_tau'])}",
      "- per student, languages whose CI includes zero: " + "; ".join(f"{s} {sum(1 for r in rows if s[0] in r['who_inconclusive'])} ({' '.join(r['lang'] for r in rows if s[0] in r['who_inconclusive'])})" for s in ST),
      f"- languages where the three students disagree on the sign of the gain: {' '.join(r['lang'] + '(' + r['signs_QMG'] + ')' for r in rows if r['students_disagree_sign'])} (order Qwen, Mistral, Gemma)",
      f"- sign flips between the two evaluations of the same seed-1 adapters (first evaluation `floor/results/floor_<student>_floor_s1.json` vs re-evaluation `fir_round3/results/ctrl_<student>_floor_s1.json`): "
      f"Qwen {' '.join(r['lang'] for r in rows if r['Qwen_reeval_flip']) or 'none'}; Mistral {' '.join(r['lang'] for r in rows if r['Mistral_reeval_flip']) or 'none'}",
      "- core-24 trainings, seeds 1 vs 2 flip sign: " + "; ".join(f"{s} {' '.join(r['lang'] for r in rows if r.get(f'{s}_core24_seed_flip')) or 'none'}" for s in ("Qwen", "Mistral")),
      "- floor-set gain (38-language training, seed 1) vs core-24 gain (25-language training, seed mean) flip sign: " + "; ".join(f"{s} {' '.join(r['lang'] for r in rows if r.get(f'{s}_floor_vs_core24_flip')) or 'none'}" for s in ("Qwen", "Mistral")), ""]
md.append("## Boundary languages\n")
g3 = lambda r, s: f"{f(r[f'{s}_gain'], 1)} [{f(r[f'{s}_lo'], 1)}, {f(r[f'{s}_hi'], 1)}]"
tr = [[r["lang"], f(r["A"], 3, 0), f(r["A_margin"], 3), "yes" if r["near_tau"] else "", r["signs_QMG"], g3(r, "Qwen"), g3(r, "Mistral"), g3(r, "Gemma"),
       f"{f(r['Qwen_gain_eval1'], 1)} / {f(r['Mistral_gain_eval1'], 1)}",
       (f"{f(r['Qwen_core24_s1'], 1)}, {f(r['Qwen_core24_s2'], 1)} / {f(r['Mistral_core24_s1'], 1)}, {f(r['Mistral_core24_s2'], 1)}" if "Qwen_core24_s1" in r else "–"),
       (f"{f(r['Qwen_heldout_transfer'], 1)} / {f(r['Mistral_heldout_transfer'], 1)}" if "Qwen_heldout_transfer" in r else "–")] for r in bd]
md += [md_table(["lang", "A", "A−τ", "|A−τ|≤0.03", "sign Q M G", "Qwen gain [CI]", "Mistral gain [CI]", "Gemma gain [CI]", "1st eval Q / M", "core-24 s1, s2: Q / M", "held-out transfer Q / M"], tr), "",
       "Columns 6–8: floor set, seed 1, re-evaluation. '1st eval': the same adapters scored on Oct 24. 'core-24': models trained on 25 languages, core test, per seed. "
       "'held-out transfer': models trained on the 25 core languages, tested on this (untrained) language, seed mean.\n",
       "## Clear languages\n",
       md_table(["lang", "A", "A−τ", "sign Q M G", "Qwen", "Mistral", "Gemma"], [[r["lang"], f(r["A"], 3, 0), f(r["A_margin"], 3), r["signs_QMG"], g3(r, "Qwen"), g3(r, "Mistral"), g3(r, "Gemma")] for r in cl]), ""]
(OUT / "bands.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md[:12]))

# ---------- figures ----------
bset = {r["lang"] for r in bd}
img = canvas(1180, 1010)
for i, s in enumerate(ST):
    p = Panel(img, (70, 60 + i * 310, 1150, 300 + i * 310), (0.46, 0.98), (-32, 22), title=f"{s} student: gain of native over translated, by language",
              xlabel="cross-lingual agreement A" if i == 2 else "", ylabel="own − translated (points)", xticks=[0.5, 0.6, 0.7, 0.8, 0.9], yticks=[-30, -20, -10, 0, 10, 20], xfmt="{:.1f}")
    p.hline(0, INK2); p.vline(TAU, label="τ = 0.830" if i == 0 else None)
    for r in rows:
        p.err(r["A"], r[f"{s}_lo"], r[f"{s}_hi"], SERIES[s])
    for r in rows:
        incl0 = not (r[f"{s}_lo"] > 0 or r[f"{s}_hi"] < 0)
        p.mark(r["A"], r[f"{s}_gain"], SERIES[s], MARK[s], r=4, hollow=incl0)
    for r in rows:
        if r["lang"] in ("am", "sw"):
            p.text(r["A"], r[f"{s}_gain"], r["lang"], dx=8, dy=-6)
legend(img, 40, 14, [("filled: CI excludes 0", INK2, "circle")]); d = ImageDraw.Draw(img)
d.ellipse([290 * SS - 8, 14 * SS - 8, 290 * SS + 8, 14 * SS + 8], fill=SURFACE, outline=INK2, width=SS); d.text((302 * SS, 14 * SS), "hollow: CI includes 0   ·   bars: 95% paired bootstrap CI over the language's 1,317 test problems   ·   38 languages, seed 1", fill=INK, font=font(11), anchor="lm")
save(img, OUT / "boundary_dotplot.png")

zl = [r for r in rows if 0.70 <= r["A"] <= 0.905]
img = canvas(1180, 560)
p = Panel(img, (70, 70, 1150, 470), (0.705, 0.908), (-18, 15), title="Around the threshold: the 19 languages with A between 0.71 and 0.91",
          xlabel="cross-lingual agreement A (markers for the three students are offset sideways for legibility)", ylabel="own − translated (points)",
          xticks=[0.72, 0.76, 0.80, 0.84, 0.88], yticks=[-15, -10, -5, 0, 5, 10, 15], xfmt="{:.2f}")
p.hline(0, INK2); p.vline(TAU, label="τ = 0.830")
# spread labels: languages with near-identical A are nudged apart on the label row only
last = -1
for r in zl:
    for k, s in enumerate(ST):
        x = r["A"] + (k - 1) * 0.0016; p.err(x, r[f"{s}_lo"], r[f"{s}_hi"], SERIES[s])
for r in zl:
    for k, s in enumerate(ST):
        x = r["A"] + (k - 1) * 0.0016; incl0 = not (r[f"{s}_lo"] > 0 or r[f"{s}_hi"] < 0)
        p.mark(x, r[f"{s}_gain"], SERIES[s], MARK[s], r=4, hollow=incl0)
row = 0
for r in zl:
    X = p.px(r["A"]); row = (row + 1) % 2 if X - last < 22 * SS else 0; last = X
    p.text(r["A"], -18, r["lang"], size=11, anchor="mb", color=INK, dy=-3 - 13 * row)
legend(img, 40, 16, [(s, SERIES[s], MARK[s]) for s in ST]); d = ImageDraw.Draw(img)
d.text((290 * SS, 16 * SS), "filled: CI excludes 0 · hollow: CI includes 0 · bars: 95% paired bootstrap CI · seed 1", fill=INK, font=font(11), anchor="lm")
save(img, OUT / "boundary_dotplot_zoom.png")
