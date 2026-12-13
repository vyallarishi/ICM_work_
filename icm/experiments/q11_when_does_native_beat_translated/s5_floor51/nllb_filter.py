"""Stage 5 (CPU, after nllb_translate.py): the strict per-row quality gate of the NLLB arms.

A translated row is KEPT only if all of these hold against its English source:
  1. every <<...>> calculator span of the source appears verbatim in the output;
  2. the multiset of number tokens is identical (no number lost, duplicated or invented);
  3. the '#### answer' line is present exactly once, is the last line, and carries the same answer;
  4. no leftover placeholder pattern like [3] or [ 3 ];
  5. the output is in the target script: for non-Latin-script languages a majority (>= 50%) of letter characters
     belong to the target script; for Latin-script languages the words are not >= 90% copied from the English;
  6. no degeneration: no 4-gram of words repeated more than max(5, source's own repetition + 2) times, and the
     alphabetic-character length ratio (output/source) lies within the per-script band;
  7. the row is non-empty. Arithmetic-only sources (no words) are judged by checks 1-4 only.
Rows that fail are dropped, not repaired. The unfiltered file is kept as sft_nllb_<source>_raw.jsonl; the filtered
rows are written to sft_nllb_<source>.jsonl (the one the training jobs read). Per-language retention and failure
counts go to nllb_<source>_filter.json. Idempotent: if the _raw file exists it is the input.

    python -m icm.experiments.q11_when_does_native_beat_translated.s5_floor51.nllb_filter own|gold
"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict

from ..common import FLOOR, FLOOR50

RUNS = FLOOR50 / "runs"
SOURCES = {"own": FLOOR / "runs/sft_own_unlabelled.jsonl", "gold": FLOOR / "runs/sft_translated.jsonl"}
CALC = re.compile(r"<<[^>]*>>"); NUM = re.compile(r"\d[\d,]*\.?\d*"); FINAL = re.compile(r"^####\s*(.+?)\s*$")
PLACE = re.compile(r"\[\s*\d+\s*\]"); WORD = re.compile(r"[^\W\d_]+", re.U)
# Unicode script name prefixes (unicodedata.name) per non-Latin target
SCRIPT = {"am": "ETHIOPIC", "ar": "ARABIC", "fa": "ARABIC", "ur": "ARABIC", "be": "CYRILLIC", "bg": "CYRILLIC", "kk": "CYRILLIC",
          "ky": "CYRILLIC", "mk": "CYRILLIC", "mn": "CYRILLIC", "ru": "CYRILLIC", "sr": "CYRILLIC", "uk": "CYRILLIC",
          "bn": "BENGALI", "el": "GREEK", "gu": "GUJARATI", "he": "HEBREW", "yi": "HEBREW", "hi": "DEVANAGARI", "ne": "DEVANAGARI",
          "hy": "ARMENIAN", "ja": "CJK|HIRAGANA|KATAKANA", "zh-cn": "CJK", "ka": "GEORGIAN", "km": "KHMER", "kn": "KANNADA",
          "ko": "HANGUL", "lo": "LAO", "ml": "MALAYALAM", "or": "ORIYA", "pa": "GURMUKHI", "ta": "TAMIL", "te": "TELUGU", "th": "THAI"}
# length band (alphabetic chars out / in): Latin/Cyrillic/Greek ~1; syllabaries and abugidas (Ethiopic, Indic, Thai,
# Lao, Khmer, Hangul) use fewer alphabetic code points per word; CJK far fewer
def band(lang):
    if lang in ("ja", "zh-cn"):
        return (0.15, 2.0)
    if lang in SCRIPT and SCRIPT[lang] not in ("CYRILLIC", "GREEK", "ARMENIAN", "GEORGIAN", "ARABIC", "HEBREW"):
        return (0.25, 3.0)
    return (0.5, 2.5)


def letters(s):
    return [c for c in s if c.isalpha()]


def script_ok(lang, text):
    ls = letters(PLACE.sub("", CALC.sub("", text)))
    if not ls:
        return False
    if lang in SCRIPT:
        pat = SCRIPT[lang]
        hit = sum(1 for c in ls if any(p in unicodedata.name(c, "") for p in pat.split("|")))
        return hit / len(ls) >= 0.50   # majority in the target script (algebra variables and LaTeX keep Latin letters)
    return True


def copied(src, out):
    """Latin-script targets: share of output words that also occur in the English source."""
    sw = set(w.lower() for w in WORD.findall(src)); ow = [w.lower() for w in WORD.findall(out)]
    return (sum(w in sw for w in ow) / len(ow)) if ow else 1.0


def max_ngram(text, n=4):
    w = WORD.findall(text)
    c = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return max(c.values()) if c else 0


def degenerate(src, out):
    """A repeated 4-gram counts as looping only if it repeats clearly more than in the English source."""
    return max_ngram(out) > max(5, max_ngram(src) + 2)


def check(lang, src, out):
    if not out.strip():
        return "empty"
    if PLACE.search(out):
        return "placeholder_left"
    if any(s not in out for s in CALC.findall(src)):
        return "calc_lost"
    if Counter(x.replace(",", "") for x in NUM.findall(src)) != Counter(x.replace(",", "") for x in NUM.findall(out)):
        return "numbers_differ"
    lines = [l for l in out.strip().split("\n") if l.strip()]
    fin = [l for l in lines if l.lstrip().startswith("####")]
    fs = [l for l in src.strip().split("\n") if l.lstrip().startswith("####")]
    if len(fin) != 1 or fin[0] != lines[-1] or not fs:
        return "final_line"
    a, b = FINAL.match(fin[0].strip()), FINAL.match(fs[-1].strip())
    if not (a and b and a.group(1).replace(",", "") == b.group(1).replace(",", "")):
        return "final_answer"
    li, lo = len(letters(src)), len(letters(out))
    if li == 0:          # arithmetic-only source (no words to translate): numbers/calc/final checks above suffice
        return None
    if not script_ok(lang, out):
        return "wrong_script"
    if lang not in SCRIPT and copied(src, out) >= 0.90:
        return "copied_english"
    if degenerate(src, out):
        return "degenerate"
    lo_b, hi_b = band(lang)
    if not (lo_b <= lo / li <= hi_b):
        return "length"
    return None


def main():
    source = sys.argv[1]; assert source in SOURCES
    canon = RUNS / f"sft_nllb_{source}.jsonl"; raw = RUNS / f"sft_nllb_{source}_raw.jsonl"
    if not raw.exists():
        canon.rename(raw)
    src = {}
    for line in open(SOURCES[source], encoding="utf-8"):
        r = json.loads(line)
        if r["lang"] == "en":
            src[r["id"].rsplit("_", 1)[1]] = r["completion"].strip()
    langs51 = set(json.load(open(RUNS / "coverage50.json"))["languages"])
    kept, seen, why = Counter(), Counter(), defaultdict(Counter)
    with open(canon, "w", encoding="utf-8") as h:
        for line in open(raw, encoding="utf-8"):
            r = json.loads(line); lang = r["lang"]; k = r["id"].rsplit("_", 1)[1]
            if lang not in langs51:      # a raw file may cover more languages; the arms use the 51 of this stage
                continue
            seen[lang] += 1
            reason = check(lang, src[k], r["completion"].strip())
            if reason is None:
                row = {k2: v for k2, v in r.items() if k2 in ("id", "lang", "prompt", "completion")}
                h.write(json.dumps(row, ensure_ascii=False) + "\n"); kept[lang] += 1
            else:
                why[lang][reason] += 1
    rep = {l: {"rows": seen[l], "kept": kept[l], "kept_pct": round(100 * kept[l] / seen[l], 1), "failed": dict(why[l])} for l in sorted(seen)}
    tot = sum(seen.values()); tk = sum(kept.values())
    rep["ALL"] = {"rows": tot, "kept": tk, "kept_pct": round(100 * tk / max(1, tot), 1), "failed": dict(sum((why[l] for l in why), Counter()))}
    json.dump(rep, open(RUNS / f"nllb_{source}_filter.json", "w"), indent=1)
    for l in sorted(seen):
        print(f"{l:6s} kept {kept[l]:5d}/{seen[l]:5d} ({rep[l]['kept_pct']:5.1f}%)  {dict(why[l])}")
    print(f"ALL kept {tk}/{tot} ({rep['ALL']['kept_pct']}%)  {rep['ALL']['failed']}")
    low = [l for l in seen if rep[l]["kept_pct"] < 50]
    if low:
        print("WARNING: languages below 50% retention:", low)


if __name__ == "__main__":
    main()
