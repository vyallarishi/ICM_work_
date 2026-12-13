"""Stage 6: shared loaders, bootstrap and a small PIL plotting helper of the rule analysis. Read-only on every
input; every script writes into rule_analysis/ (or Q11_OUT_DIR) and reads the earlier scripts' tables from there.

The bootstrap here uses 10,000 resamples and average ranks for ties, unlike the stage scorers (2,000 resamples, no
ties handling: ../common.py), so the two are kept apart. `load_result` and `cluster_ci` follow the logic of
s3_gemma_writer/bootstrap_cis.py (per-item 'correct' lists in eval-row order; clusters = GSM8K problem id).

Evaluation used for the Qwen and Mistral students: fir_round3/results/ctrl_<student>_floor_s1.json (the stage-R
re-evaluation: translated / own / routed / random_mix / union / oracle scored in one job). The first evaluation of
the same three adapters (floor/results/floor_<student>_floor_s1.json, Oct 24) is loaded as 'eval1' and used only
for the between-evaluation comparison. All accuracies are recomputed from the 'correct' lists (the files store
accuracies rounded to 4 decimals)."""
import json, math
import numpy as np

from ..common import CORE as F
from ..common import NVS as N
from ..common import FLOOR_INPUTS, RECORD_GEMMA25, RECORD_QWEN66, RULES, TAU, language_selection, out_dir  # noqa: F401

OUT = out_dir(RULES)
STUDENTS = {"Qwen": "Qwen3-14B-Base", "Mistral": "Mistral-Nemo-Base-2407", "Gemma": "gemma-3-12b-pt-text"}
B = 10000
SRC = {
    "coverage": "floor/runs/coverage.json", "eval_floor": "floor/runs/eval_floor.jsonl",
    "floor_inputs": str(FLOOR_INPUTS), "agreement": "hypotheses/agreement.json",
    "web": "handoff/data/language_selection.json",
    "chain": "rule_analysis/chain_correctness.json",
    "Qwen": "fir_round3/results/ctrl_Qwen3-14B-Base_floor_s1.json",
    "Mistral": "fir_round3/results/ctrl_Mistral-Nemo-Base-2407_floor_s1.json",
    "Gemma": "fir_round3/results/floor_gemma-3-12b-pt-text_floor_s1.json",
    "Qwen_eval1": "floor/results/floor_Qwen3-14B-Base_floor_s1.json",
    "Mistral_eval1": "floor/results/floor_Mistral-Nemo-Base-2407_floor_s1.json",
}


def jl(p):
    return json.load(open(p))


def load_eval(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    lang = np.array([r["lang"] for r in rows]); pid = np.array([int(r["id"].rsplit("_", 1)[1]) for r in rows])
    return lang, pid


def load_result(path, n_rows=None):
    """{arm: 0/1 float array in eval-row order}. Arm names keep their seed suffix (e.g. translated_s1)."""
    d = jl(path)
    if n_rows is not None:
        assert d["n_prompts"] == n_rows, (path, d["n_prompts"], n_rows)
    return {k: np.array(v["correct"], dtype=float) for k, v in d["arms"].items()}


def strip(arms, tag="_s1"):
    """Drop the seed tag and rename oracle_<student> -> oracle."""
    out = {}
    for k, v in arms.items():
        k = k[: -len(tag)] if k.endswith(tag) else k
        out["oracle" if k.startswith("oracle_") else k] = v
    return out


def per_lang(c, lang, langs):
    return {l: 100 * c[lang == l].mean() for l in langs}


# ---------- bootstrap ----------
def paired_ci(d, rng, b=B):
    """95% CI of mean(d), d = per-problem paired difference within one language. Resampling problems with
    replacement is exactly a multinomial draw over the distinct values of d, so it is done that way."""
    vals, cnt = np.unique(d, return_counts=True); n = len(d)
    means = rng.multinomial(n, cnt / n, size=b) @ vals / n
    lo, hi = np.percentile(means, [2.5, 97.5])
    return 100 * d.mean(), 100 * lo, 100 * hi


def cluster_ci(diff, pid, rng, b=B):
    """Problem-clustered bootstrap of mean(diff) over all rows (as s3_gemma_writer/bootstrap_cis.py ci())."""
    ids, inv = np.unique(pid, return_inverse=True)
    per = np.bincount(inv, weights=diff); cnt = np.bincount(inv).astype(float)
    s = rng.integers(0, len(ids), size=(b, len(ids)))
    boots = per[s].sum(1) / cnt[s].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * diff.mean(), 100 * lo, 100 * hi


def cluster_ci_langmean(diff, pid, lang, langs, rng, b=B):
    """Same, for the equal-weight-per-language mean of diff (each language's rows weighted 1/n_lang)."""
    w = np.zeros(len(diff))
    for l in langs:
        m = lang == l; w[m] = 1.0 / m.sum() / len(langs)
    ids, inv = np.unique(pid, return_inverse=True)
    per = np.bincount(inv, weights=diff * w)
    s = rng.integers(0, len(ids), size=(b, len(ids)))
    boots = per[s].sum(1) * (len(ids) / len(ids))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * (diff * w).sum(), 100 * lo, 100 * hi


# ---------- statistics ----------
def rank(x):
    """Average ranks (ties share the mean rank)."""
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[o[j + 1]] == x[o[i]]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2; i = j + 1
    return r


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def sign_threshold(xs, gains):
    """Threshold t maximising sign accuracy of the rule 'native iff x >= t' against gain > 0; ties -> midpoint of
    the tied candidates (same convention as s3_gemma_writer/pooled_thresholds.py thr()). Returns (t, accuracy, t_lo, t_hi)."""
    u = sorted(set(xs)); best, cands = -1, []
    for i in range(len(u) + 1):
        t = ((u[i - 1] if i else u[0] - 1e-3) + (u[i] if i < len(u) else u[-1] + 1e-3)) / 2
        acc = sum((g > 0) == (x >= t) for x, g in zip(xs, gains)) / len(xs)
        if acc > best + 1e-12:
            best, cands = acc, [t]
        elif abs(acc - best) < 1e-12:
            cands.append(t)
    return float(np.mean(cands)), best, min(cands), max(cands)


def logistic_fit(x, y, ridge=1e-2, iters=200):
    """P(y=1) = sigmoid(a + b*z), z = standardised x; Newton with a small ridge on b (the classes can be
    separable). Returns (crossing point x50 in original units, slope per unit x, a, b)."""
    x = np.asarray(x, float); y = np.asarray(y, float); mu, sd = x.mean(), x.std()
    z = (x - mu) / sd; X = np.column_stack([np.ones(len(z)), z]); w = np.zeros(2); R = np.diag([0.0, ridge])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (p - y) + R @ w
        H = X.T @ (X * (p * (1 - p))[:, None]) + R + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g); w = w - step
        if np.abs(step).max() < 1e-10:
            break
    x50 = mu - sd * w[0] / w[1] if w[1] else float("nan")
    return float(x50), float(w[1] / sd), float(w[0]), float(w[1])


# ---------- the 38-language floor set ----------
def floor_data():
    """Everything the per-language analyses need for the 38-language set."""
    cov = jl(N / SRC["coverage"]); fi = jl(FLOOR_INPUTS); ag = jl(N / SRC["agreement"])["full66"]
    langs = list(cov["route"]); lang, pid = load_eval(N / SRC["eval_floor"])
    assert all(abs(cov["A"][l] - fi["A"][l]) < 1e-12 and abs(cov["A"][l] - ag[l]["A"]) < 1e-12 for l in langs)
    assert all(abs(fi["S"][l] - ag[l]["S"]) < 1e-12 for l in langs) and cov["route"] == fi["a_route"]
    sel = language_selection()
    web = {l["code"]: l["cc_pct"] for v in list(sel["core"]["tiers"].values()) + list(sel["extension"]["per_tier"].values())
           for l in (v["langs"] if isinstance(v, dict) else v)}
    chain = jl(OUT / "chain_correctness.json")["qwen"]
    sig = {"A": {l: cov["A"][l] for l in langs}, "S": {l: fi["S"][l] for l in langs},
           "corr": {l: chain[l]["corr_pool"] for l in langs},
           "logweb": {l: (math.log10(web[l]) if l in web else None) for l in langs}}  # en has no cc_pct in the file
    arms = {s: strip(load_result(N / SRC[s], len(lang))) for s in STUDENTS}
    eval1 = {s: strip(load_result(N / SRC[s + "_eval1"], len(lang))) for s in ("Qwen", "Mistral")}
    acc = {s: {a: per_lang(c, lang, langs) for a, c in arms[s].items()} for s in STUDENTS}
    core25 = fi["core25"]
    group = {l: ("core" if l in core25 else "below" if l in ("am", "mn", "cy", "km", "ky") else "band") for l in langs}
    return dict(langs=langs, lang=lang, pid=pid, sig=sig, arms=arms, eval1=eval1, acc=acc, route=cov["route"],
                s_thr={k: fi["s_thresholds"][v] for k, v in STUDENTS.items()},
                s_route={k: fi["s_route"][v] for k, v in STUDENTS.items()},
                oracle_route={k: fi["oracle_route"][v] for k, v in STUDENTS.items()}, group=group, core25=core25,
                n={l: int((lang == l).sum()) for l in langs})


def recombine(arms, lang, choose_native):
    """Per-item correct vector that takes own_unlabelled in languages where choose_native[l] else translated."""
    out = arms["translated"].copy()
    for l, nat in choose_native.items():
        if nat:
            m = lang == l; out[m] = arms["own_unlabelled"][m]
    return out


def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def f(x, d=2, plus=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:+.{d}f}" if plus else f"{x:.{d}f}"


# ---------- minimal plotting on PIL (no matplotlib in the project venv) ----------
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"Qwen": "#2a78d6", "Mistral": "#eb6834", "Gemma": "#1baf7a"}   # dataviz reference palette slots 1-3, fixed order
SERIES4 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARK = {"Qwen": "circle", "Mistral": "square", "Gemma": "triangle"}       # shape = second encoding besides colour
SS = 2  # supersampling factor


def font(size, bold=False):
    for p in (("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"),):
        try:
            return ImageFont.truetype(p, size * SS)
        except OSError:
            pass
    return ImageFont.load_default(size=size * SS)


class Panel:
    """One x/y panel inside a shared image. Coordinates given in data units."""
    def __init__(self, img, box, xlim, ylim, title="", xlabel="", ylabel="", xticks=None, yticks=None, xfmt="{:g}", yfmt="{:g}"):
        self.d = ImageDraw.Draw(img); self.x0, self.y0, self.x1, self.y1 = [v * SS for v in box]
        self.xlim, self.ylim = xlim, ylim; d = self.d
        d.rectangle([self.x0, self.y0, self.x1, self.y1], fill=SURFACE)
        for t in (yticks or []):
            y = self.py(t); d.line([self.x0, y, self.x1, y], fill=GRID, width=SS)
            d.text((self.x0 - 6 * SS, y), yfmt.format(t), fill=INK2, font=font(11), anchor="rm")
        for t in (xticks or []):
            x = self.px(t); d.line([x, self.y1, x, self.y1 + 4 * SS], fill=INK2, width=SS)
            d.text((x, self.y1 + 7 * SS), xfmt.format(t), fill=INK2, font=font(11), anchor="ma")
        d.line([self.x0, self.y1, self.x1, self.y1], fill=INK2, width=SS)
        d.text((self.x0 - 44 * SS, self.y0 - 28 * SS), title, fill=INK, font=font(13, True), anchor="ls")
        d.text(((self.x0 + self.x1) / 2, self.y1 + 26 * SS), xlabel, fill=INK2, font=font(12), anchor="ma")
        if ylabel:
            d.text((self.x0 - 44 * SS, self.y0 - 10 * SS), ylabel, fill=INK2, font=font(11), anchor="ls")

    def px(self, x):
        return self.x0 + (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (self.x1 - self.x0)

    def py(self, y):
        y = min(max(y, self.ylim[0]), self.ylim[1])
        return self.y1 - (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (self.y1 - self.y0)

    def vline(self, x, color=INK2, dash=True, label=None):
        X = self.px(x); y = self.y0
        while y < self.y1:
            self.d.line([X, y, X, min(y + (5 * SS if dash else 1e9), self.y1)], fill=color, width=SS); y += 9 * SS if dash else 1e9
        if label:
            self.d.text((X + 4 * SS, self.y0 + 2 * SS), label, fill=INK2, font=font(10), anchor="la")

    def hline(self, y, color=INK2, width=1):
        Y = self.py(y); self.d.line([self.x0, Y, self.x1, Y], fill=color, width=width * SS)

    def err(self, x, lo, hi, color):
        X = self.px(x); self.d.line([X, self.py(lo), X, self.py(hi)], fill=color, width=SS)

    def mark(self, x, y, color, shape="circle", r=4, hollow=False):
        X, Y, r = self.px(x), self.py(y), r * SS; fill = SURFACE if hollow else color; ring = color if hollow else SURFACE
        if shape == "circle":
            self.d.ellipse([X - r, Y - r, X + r, Y + r], fill=fill, outline=ring, width=SS)
        elif shape == "square":
            self.d.rectangle([X - r, Y - r, X + r, Y + r], fill=fill, outline=ring, width=SS)
        else:
            self.d.polygon([(X, Y - r * 1.2), (X - r * 1.1, Y + r * 0.9), (X + r * 1.1, Y + r * 0.9)], fill=fill, outline=ring)

    def line(self, xs, ys, color, width=2):
        pts = [(self.px(x), self.py(y)) for x, y in zip(xs, ys)]
        self.d.line(pts, fill=color, width=width * SS, joint="curve")

    def text(self, x, y, s, size=10, anchor="la", color=INK2, dx=0, dy=0):
        self.d.text((self.px(x) + dx * SS, self.py(y) + dy * SS), s, fill=color, font=font(size), anchor=anchor)


def canvas(w, h):
    return Image.new("RGB", (w * SS, h * SS), SURFACE)


def legend(img, x, y, items, size=11):
    """items: [(label, color, shape)]; drawn left to right from (x, y)."""
    d = ImageDraw.Draw(img); X = x * SS; Y = y * SS
    for label, color, shape in items:
        r = 4 * SS
        if shape == "circle":
            d.ellipse([X - r, Y - r, X + r, Y + r], fill=color)
        elif shape == "square":
            d.rectangle([X - r, Y - r, X + r, Y + r], fill=color)
        elif shape == "triangle":
            d.polygon([(X, Y - r * 1.2), (X - r * 1.1, Y + r * 0.9), (X + r * 1.1, Y + r * 0.9)], fill=color)
        else:
            d.line([X - 2 * r, Y, X + r, Y], fill=color, width=2 * SS)
        d.text((X + 8 * SS, Y), label, fill=INK, font=font(size), anchor="lm")
        X += (22 + 7 * len(label)) * SS


def save(img, path):
    img.resize((img.width // SS, img.height // SS), Image.LANCZOS).save(path)
