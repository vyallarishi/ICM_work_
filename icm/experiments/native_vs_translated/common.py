"""Shared code of the native-vs-translated stages (README.md): where the data lives, the language
groups, how a model-written chain is picked for a training row, the label-free statistics A and
S, and the statistics every scorer uses.

No data is in git. Every path below points outside the repository and moves with an environment
variable:

    ICM_DATA_DIR      small files (training sets, result JSONs, reports); default ~/multilingual_icm/data
    ICM_SCRATCH_DIR   large files (generation records, dataset, models, adapters); default $SCRATCH/multilingual-icm
    RECORD_GEMMA      folder name of the Gemma generation record under <scratch>/results
    FLOOR50_NAME      folder name of the 51-language stage under native_vs_sft/ (default floor50)
    Q11_OUT_DIR       scorers write their reports here instead of the stage's data folder
"""
import hashlib
import json
import os
import random
import re
import statistics as st
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from ...method import data
from ..q09_does_the_dataset_beat_translation.build_sft_sets import SEED, completion_of, prompt_of  # noqa: F401

# ---------- where things are ----------
REPO = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("ICM_DATA_DIR", Path.home() / "multilingual_icm" / "data"))
SCRATCH = Path(os.environ.get("ICM_SCRATCH_DIR",
                              Path(os.environ.get("SCRATCH", Path.home() / "scratch")) / "multilingual-icm"))

NVS = DATA / "native_vs_sft"            # one folder per stage: runs/ (training and test files), results/
CORE = DATA / "findings"                # the 25-language runs: runs_core24/, runs_all67/, results/
RUNS_CORE24, RUNS_ALL67, CORE_RESULTS = CORE / "runs_core24", CORE / "runs_all67", CORE / "results"
HYP = NVS / "hypotheses"                                   # stage 1 statistics and verdicts
FLOOR = NVS / "floor"                                      # stage 2
GEMMA = NVS / "gemma"                                      # stage 3
CONTROLS = NVS / "fir_round3"                              # stage 4 (folder name of the original runs)
FLOOR50 = NVS / os.environ.get("FLOOR50_NAME", "floor50")  # stage 5
RULES = NVS / "rule_analysis"                              # stage 6

RECORDS = SCRATCH / "results"           # generation records: <record>/final/pooled/generated/<lang>.jsonl
RECORD_QWEN66 = RECORDS / "qwen3-14b-full66-7473"          # Qwen3-14B, 67 languages x 7,473 problems
RECORD_QWEN37 = RECORDS / "qwen3-14b-full37-1500"          # Qwen3-14B, 37 languages x 1,500 problems
RECORD_GEMMA25 = RECORDS / os.environ.get("RECORD_GEMMA", "gemma3-12b-core25-7473-mt8")  # Gemma-3-12B, core 25
DATASET = SCRATCH / "assets" / "datasets" / "gsm8k-106"

# language tiers, web shares and the core / extension sets (frozen; the copy the repository already ships)
LANGUAGE_SELECTION = Path(os.environ.get("LANGUAGE_SELECTION", REPO / "handoff" / "data" / "language_selection.json"))
# frozen per-language S, A, routes and thresholds of the 38-language set (stage 4 onwards)
FLOOR_INPUTS = Path(__file__).resolve().parent / "s4_controls" / "inputs" / "floor_inputs.json"

# ---------- frozen constants ----------
TAU = 0.830                                               # agreement floor, fitted once in stage 1
BELOW = ["am", "mn", "cy", "km", "ky"]                    # extension languages below the floor
BAND = ["yi", "ka", "lo", "or", "ml", "kk", "gu", "pa"]   # extension languages just above it
NEW = ["pt", "it", "nl", "pl", "cs", "ar", "fa", "he", "hi", "el", "ta", "ne", "ur"]   # added in stage 5
QWEN, MISTRAL, GEMMA_STUDENT = "Qwen3-14B-Base", "Mistral-Nemo-Base-2407", "gemma-3-12b-pt-text"


def language_selection():
    return json.load(open(LANGUAGE_SELECTION))


def core25(sel):
    """English + the 24 core languages, in the selection file's order."""
    return ["en"] + [l["code"] for v in sel["core"]["tiers"].values() for l in v["langs"]]


def web_share(sel):
    """{language: share of web text (%)} for the core and extension languages."""
    return {l["code"]: l["cc_pct"]
            for v in list(sel["core"]["tiers"].values()) + list(sel["extension"]["per_tier"].values())
            for l in (v["langs"] if isinstance(v, dict) else v)}


def out_dir(stage_dir):
    """Where a scorer writes its report: the stage's data folder, or Q11_OUT_DIR if set."""
    d = Path(os.environ["Q11_OUT_DIR"]) if os.environ.get("Q11_OUT_DIR") else Path(stage_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------- files ----------
def rows(path, langs=None):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if langs is None or r["lang"] in langs:
            yield r


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Report:
    """Collects the lines a scorer prints, to write them as its report."""
    def __init__(self):
        self.lines = []

    def __call__(self, s=""):
        self.lines.append(s); print(s)

    def write(self, path):
        Path(path).write_text("\n".join(self.lines) + "\n", encoding="utf-8")


# ---------- picking a model-written chain for a training row (no gold anywhere) ----------
def own_chain(iid, chains):
    """One usable chain of the pool, uniformly at random with a per-pool seed."""
    cands = [c for c in chains if completion_of(c["text"])]
    return random.Random(f"{SEED}-{iid}-own").choice(cands) if cands else None


# The chain check. A chain is usable for language L only if
#   1. it has a '####' line and that line carries a number equal to the chain's parsed answer
#      (rejects rows cut at an echoed instruction such as '#### <numeric answer>');
#   2. it is written in L: for non-Latin-script languages at least half of its letters are in L's
#      script; for Latin-script languages other than English, fewer than 10% of its words are
#      distinctive English function words.
SCRIPT = {"am": "ETHIOPIC", "ar": "ARABIC", "fa": "ARABIC", "ur": "ARABIC", "be": "CYRILLIC", "bg": "CYRILLIC", "kk": "CYRILLIC",
          "ky": "CYRILLIC", "mk": "CYRILLIC", "mn": "CYRILLIC", "ru": "CYRILLIC", "sr": "CYRILLIC", "uk": "CYRILLIC",
          "bn": "BENGALI", "el": "GREEK", "gu": "GUJARATI", "he": "HEBREW", "yi": "HEBREW", "hi": "DEVANAGARI", "ne": "DEVANAGARI",
          "hy": "ARMENIAN", "ja": "CJK|HIRAGANA|KATAKANA", "zh-cn": "CJK", "ka": "GEORGIAN", "km": "KHMER", "kn": "KANNADA",
          "ko": "HANGUL", "lo": "LAO", "ml": "MALAYALAM", "or": "ORIYA", "pa": "GURMUKHI", "ta": "TAMIL", "te": "TELUGU", "th": "THAI"}
ENGLISH = frozenset("the and are has have she each which there then therefore with from this that will would were their they".split())
CALC = re.compile(r"<<[^>]*>>"); WORD = re.compile(r"[^\W\d_]+", re.U); FINAL = re.compile(r"^\s*####\s*(.*?)\s*$")
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")
REDRAW_LABEL = "own-v2"   # frozen seed label of the redraw; changing it changes which chain is redrawn


def in_language(lang, text):
    body = CALC.sub("", text)
    if lang == "en":
        return True
    if lang in SCRIPT:
        ls = [c for c in body if c.isalpha()]
        if not ls:
            return True          # arithmetic only: nothing to judge
        names = SCRIPT[lang].split("|")
        return sum(1 for c in ls if any(p in unicodedata.name(c, "") for p in names)) / len(ls) >= 0.5
    words = [w.lower() for w in WORD.findall(body)]
    return not words or sum(w in ENGLISH for w in words) / len(words) < 0.10


def final_ok(completion, answer):
    """The completion's last line is '#### <number>' and the number equals the chain's parsed answer."""
    m = FINAL.match(completion.strip().split("\n")[-1])
    if not m:
        return False
    n = NUMBER.search("".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" and not c.isascii() else c for c in m.group(1)))
    return bool(n) and data.match(data.norm(n.group(0)), answer)


def usable(lang, chain):
    comp = completion_of(chain["text"])
    return bool(comp) and final_ok(comp, chain["answer"]) and in_language(lang, comp)


def checked_own_chain(iid, lang, chains):
    """own_chain with the chain check: the seeded pick is kept when it passes; otherwise one of the
    passing chains is drawn with the same seeded generator. Returns (chain or None, 'same' | 'redrawn' | 'none')."""
    cands = [c for c in chains if completion_of(c["text"])]
    if not cands:
        return None, "none"
    first = random.Random(f"{SEED}-{iid}-own").choice(cands)       # the pick of own_chain
    if usable(lang, first):
        return first, "same"
    good = [c for c in cands if usable(lang, c)]
    return (random.Random(f"{SEED}-{iid}-{REDRAW_LABEL}").choice(good), "redrawn") if good else (None, "none")


# ---------- label-free statistics of a generation record ----------
def pluralities(path):
    """{original_id: (plurality, share)} and {original_id: gold} over usable chains."""
    out, gold = {}, {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        answers = [data.norm(c.get("pred_number")) for c in r.get("candidates", [])
                   if (c.get("text") or "").strip() and c.get("finish_reason") != "length"]
        answers = [a for a in answers if a is not None]
        if not answers:
            continue
        cnt = Counter(answers)
        top = max(cnt, key=lambda a: (cnt[a], a))
        out[int(r["original_id"])] = (top, cnt[top] / len(answers))
        gold[int(r["original_id"])] = data.norm(r.get("gold_number"))
    return out, gold


def majority(answers):
    """Majority of a list of normalised answers, with tolerance-aware grouping; None if empty."""
    groups = []  # [representative, count]
    for a in answers:
        for g in groups:
            if data.match(a, g[0]):
                g[1] += 1
                break
        else:
            groups.append([a, 1])
    return max(groups, key=lambda g: (g[1], g[0]))[0] if groups else None


def agreement(plur, langs, jury):
    """A(L) for each L in langs: the share of problems where L's plurality matches the majority of
    the other languages' pluralities; jury = the other languages in `jury`."""
    A = {}
    problems = set.union(*(set(plur[l]) for l in langs))
    for L in langs:
        hits = n = 0
        for p in problems:
            if p not in plur[L]:
                continue
            others = [plur[J][p][0] for J in jury if J != L and p in plur[J]]
            if len(others) < 2:
                continue
            n += 1
            hits += data.match(plur[L][p][0], majority(others))
        A[L] = hits / n if n else None
    return A


def record_statistics(record, langs=None):
    """Per-language pluralities and gold of a record: ({lang: plur}, {lang: gold})."""
    plur, gold = {}, {}
    for path in sorted((Path(record) / "final/pooled/generated").glob("*.jsonl")):
        if langs is None or path.stem in langs:
            plur[path.stem], gold[path.stem] = pluralities(path)
            print(f"{Path(record).name}/{path.stem}: {len(plur[path.stem])} pools", flush=True)
    return plur, gold


def self_consistency(plur_lang):
    """S: mean within-pool plurality share."""
    return sum(s for _, s in plur_lang.values()) / len(plur_lang)


def plurality_accuracy(plur_lang, gold_lang):
    return sum(data.match(a, gold_lang[p]) for p, (a, _) in plur_lang.items()) / len(plur_lang)


# ---------- statistics of the scorers ----------
def rank(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x)
    for k, i in enumerate(o):
        r[i] = k
    return r


def spearman(x, y):
    return st.correlation(rank(x), rank(y)) if len(x) > 2 else float("nan")


def sign_threshold(pairs):
    """pairs = [(x, gain)]: the threshold t that maximises the sign accuracy of 'gain > 0 iff x >= t';
    ties -> mean of the tied candidates (midpoints between neighbouring x). Returns (t, accuracy)."""
    xs = sorted(set(p[0] for p in pairs)); best, cands = -1, []
    for i in range(len(xs) + 1):
        lo = xs[i - 1] if i else xs[0] - 1e-3
        hi = xs[i] if i < len(xs) else xs[-1] + 1e-3
        t = (lo + hi) / 2
        acc = sum((g > 0) == (x >= t) for x, g in pairs) / len(pairs)
        if acc > best + 1e-12:
            best, cands = acc, [t]
        elif abs(acc - best) < 1e-12:
            cands.append(t)
    return st.mean(cands), best


def cluster_ci(a, b, pid, rng, n_boot=2000, mask=None):
    """Paired bootstrap of mean(a - b) in points, resampling GSM8K problems (the same problem in
    every language moves together). a, b: per-item 0/1 arrays in test-file order. Returns (mean, lo, hi)."""
    if mask is not None:
        a, b, pid = a[mask], b[mask], pid[mask]
    diff = a - b; ids = np.unique(pid); idx = {p: np.flatnonzero(pid == p) for p in ids}
    per = np.array([diff[idx[p]].sum() for p in ids]); cnt = np.array([len(idx[p]) for p in ids]); boots = []
    for _ in range(n_boot):
        s = rng.integers(0, len(ids), len(ids)); boots.append(per[s].sum() / cnt[s].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * diff.mean(), 100 * lo, 100 * hi


def ci_text(a, b, pid, rng, n_boot=2000):
    m, lo, hi = cluster_ci(a, b, pid, rng, n_boot)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"
