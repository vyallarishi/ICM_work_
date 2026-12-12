"""Label-free validity test for a generated chain used as a training completion (floor50 v2, 2026-12-12).

A chain is usable for language L only if
  1. it has a '####' line (completion_of), and that line carries a number equal to the chain's parsed answer
     (rejects rows cut at an echoed instruction such as '#### <numeric answer>');
  2. it is written in L: for non-Latin-script languages at least half of its letters are in L's script; for
     Latin-script languages other than English, fewer than 10% of its words are distinctive English function words.
No gold answer is used. own_chain_v2 keeps the original seeded pick when it passes, so rows only change where the
original pick was invalid; otherwise it draws from the passing chains with the same seeded generator."""
import random
import re
import unicodedata

SCRIPT = {"am": "ETHIOPIC", "ar": "ARABIC", "fa": "ARABIC", "ur": "ARABIC", "be": "CYRILLIC", "bg": "CYRILLIC", "kk": "CYRILLIC",
          "ky": "CYRILLIC", "mk": "CYRILLIC", "mn": "CYRILLIC", "ru": "CYRILLIC", "sr": "CYRILLIC", "uk": "CYRILLIC",
          "bn": "BENGALI", "el": "GREEK", "gu": "GUJARATI", "he": "HEBREW", "yi": "HEBREW", "hi": "DEVANAGARI", "ne": "DEVANAGARI",
          "hy": "ARMENIAN", "ja": "CJK|HIRAGANA|KATAKANA", "zh-cn": "CJK", "ka": "GEORGIAN", "km": "KHMER", "kn": "KANNADA",
          "ko": "HANGUL", "lo": "LAO", "ml": "MALAYALAM", "or": "ORIYA", "pa": "GURMUKHI", "ta": "TAMIL", "te": "TELUGU", "th": "THAI"}
ENGLISH = frozenset("the and are has have she each which there then therefore with from this that will would were their they".split())
CALC = re.compile(r"<<[^>]*>>"); WORD = re.compile(r"[^\W\d_]+", re.U); FINAL = re.compile(r"^\s*####\s*(.*?)\s*$")
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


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


def final_ok(completion, answer, norm, match):
    """The completion's last line is '#### <number>' and the number equals the chain's parsed answer."""
    m = FINAL.match(completion.strip().split("\n")[-1])
    if not m:
        return False
    n = NUMBER.search("".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" and not c.isascii() else c for c in m.group(1)))
    return bool(n) and match(norm(n.group(0)), answer)


def usable(lang, chain, completion_of, norm, match):
    comp = completion_of(chain["text"])
    return bool(comp) and final_ok(comp, chain["answer"], norm, match) and in_language(lang, comp)


def own_chain_v2(iid, lang, chains, completion_of, norm, match, seed):
    """Returns (chain or None, 'same' | 'redrawn' | 'none')."""
    cands = [c for c in chains if completion_of(c["text"])]
    if not cands:
        return None, "none"
    first = random.Random(f"{seed}-{iid}-own").choice(cands)       # the v1 rule (build_arms.own_chain)
    if usable(lang, first, completion_of, norm, match):
        return first, "same"
    good = [c for c in cands if usable(lang, c, completion_of, norm, match)]
    return (random.Random(f"{seed}-{iid}-own-v2").choice(good), "redrawn") if good else (None, "none")
