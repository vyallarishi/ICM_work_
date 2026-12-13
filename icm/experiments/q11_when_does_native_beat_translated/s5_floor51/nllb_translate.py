"""Stage 5 (GPU, one H100): translate English GSM8K solutions into the 50 target languages with NLLB-200-3.3B,
keeping the arithmetic intact (the levelled arms nllb_own / nllb_gold).

  --source own   the Qwen English chain chosen for own_unlabelled (en rows of floor/runs/sft_own_unlabelled.jsonl)
  --source gold  the human English solution (en rows of floor/runs/sft_translated.jsonl)

Pass 1: mask <<...>> spans, the '#### answer' line and every number as [k]; split into lines and sentences; units
without letters bypass the translator; translate; restore. Output digits and brackets are normalised first
(Devanagari/Arabic-Indic/full-width digits -> ASCII, full-width brackets -> ASCII), which recovers tags like [१]
or ［3］. Rows that fail the strict gate of nllb_filter.check are re-translated in Pass 2 with only the <<...>>
spans and the '####' line masked (numbers left in the text), and gated again. Rows that still fail get Pass 3, a
sentence-level mix (no new translation): each sentence takes its pass-1 translation if that sentence kept its
placeholders and numbers, else its pass-2 translation; the mix is gated again. The row written is the first
attempt that passes the gate, else the pass-1 attempt (the filter job drops it). Prompts come from the target
language's rows of runs_all67/sft_translated.jsonl, so within a language only the solution differs.
Output: <out-dir>/sft_nllb_<source>_raw.jsonl (all rows, field "pass" = 1, 2, 3 or 0) and nllb_<source>_fidelity.json.
Default languages: the 50 non-English languages of <out-dir>/coverage50.json. Resumable per language with --resume.

    python -m icm.experiments.q11_when_does_native_beat_translated.s5_floor51.nllb_translate \
        --model <dir> --source own|gold --out-dir <runs dir> [--batch 128] [--resume]
"""
import argparse
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from ..common import FLOOR, RUNS_ALL67
from .nllb_filter import check as gate

CODES = {"af": "afr_Latn", "am": "amh_Ethi", "ar": "arb_Arab", "az": "azj_Latn", "be": "bel_Cyrl", "bg": "bul_Cyrl",
         "bn": "ben_Beng", "bs": "bos_Latn", "ca": "cat_Latn", "cs": "ces_Latn", "cy": "cym_Latn", "da": "dan_Latn",
         "de": "deu_Latn", "el": "ell_Grek", "es": "spa_Latn", "eu": "eus_Latn", "fa": "pes_Arab", "fr": "fra_Latn",
         "gl": "glg_Latn", "gu": "guj_Gujr", "he": "heb_Hebr", "hi": "hin_Deva", "hr": "hrv_Latn", "hu": "hun_Latn",
         "hy": "hye_Armn", "id": "ind_Latn", "it": "ita_Latn", "ja": "jpn_Jpan", "ka": "kat_Geor", "kk": "kaz_Cyrl",
         "km": "khm_Khmr", "kn": "kan_Knda", "ko": "kor_Hang", "ky": "kir_Cyrl", "lo": "lao_Laoo", "lt": "lit_Latn",
         "mk": "mkd_Cyrl", "ml": "mal_Mlym", "mn": "khk_Cyrl", "ms": "zsm_Latn", "ne": "npi_Deva", "nl": "nld_Latn",
         "no": "nob_Latn", "or": "ory_Orya", "pa": "pan_Guru", "pl": "pol_Latn", "pt": "por_Latn", "ro": "ron_Latn",
         "ru": "rus_Cyrl", "sk": "slk_Latn", "sl": "slv_Latn", "sq": "als_Latn", "sr": "srp_Cyrl", "sv": "swe_Latn",
         "sw": "swh_Latn", "ta": "tam_Taml", "te": "tel_Telu", "th": "tha_Thai", "tl": "tgl_Latn", "tr": "tur_Latn",
         "uk": "ukr_Cyrl", "ur": "urd_Arab", "uz": "uzn_Latn", "vi": "vie_Latn", "yi": "ydd_Hebr", "zh-cn": "zho_Hans"}
ALL67 = RUNS_ALL67 / "sft_translated.jsonl"
SOURCES = {"own": FLOOR / "runs/sft_own_unlabelled.jsonl", "gold": FLOOR / "runs/sft_translated.jsonl"}

MASK = re.compile(r"<<[^>]*>>|####[^\n]*|\d[\d,]*\.?\d*")       # pass 1: spans, answer line, numbers
MASK2 = re.compile(r"<<[^>]*>>|####[^\n]*")                     # pass 2: spans and answer line only
CALC = re.compile(r"<<[^>]*>>")
NUM = re.compile(r"\d[\d,]*\.?\d*")
FINAL = re.compile(r"####\s*(.+?)\s*$", re.M)
SENT = re.compile(r"(?<=[.!?])\s+")
LETTER = re.compile(r"[A-Za-z]")
PLACE = re.compile(r"\[\s*(\d+)\s*\]")
FULLWIDTH = {ord("［"): "[", ord("］"): "]", ord("【"): "[", ord("】"): "]", ord("〔"): "[", ord("〕"): "]"}


def normalise(text):
    text = text.translate(FULLWIDTH)
    return "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" and not c.isascii() else c for c in text)


def mask(text, pattern=MASK):
    slots = []
    def put(m):
        slots.append(m.group(0)); return f"[{len(slots) - 1}]"
    return pattern.sub(put, text), slots


def unmask(text, slots):
    seen = set()
    def back(m):
        k = int(m.group(1))
        if k < len(slots):
            seen.add(k); return slots[k]
        return m.group(0)
    return PLACE.sub(back, normalise(text)), seen


@torch.inference_mode()
def translate(model, tok, texts, tgt, batch):
    res = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    bos = tok.convert_tokens_to_ids(tgt)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        gen = model.generate(**enc, forced_bos_token_id=bos, max_new_tokens=256, num_beams=1, do_sample=False)
        for i, g in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            res[i] = g.strip()
    return res


def run_pass(model, tok, lang, keys, src, batch, pattern):
    """Translate every chain in keys under the given mask pattern; returns ({key: restored text},
    {key: (masked source units, translated units, slots)}) -- the second for the sentence-level mix of pass 3."""
    units, owners, masked, slots_all, origs = [], [], [], [], []
    for k in keys:
        m, slots = mask(src[k], pattern); slots_all.append(slots)
        lines = [[u.strip() for u in SENT.split(ln) if u.strip()] for ln in m.split("\n") if ln.strip()]
        masked.append(lines); origs.append([list(x) for x in lines])
        for li, sents in enumerate(lines):
            for si, u in enumerate(sents):
                if LETTER.search(u):
                    units.append(u); owners.append((len(masked) - 1, li, si))
    tr = translate(model, tok, units, CODES[lang], batch)
    for (ci, li, si), t in zip(owners, tr):
        masked[ci][li][si] = t
    out = {}
    for ci, k in enumerate(keys):
        text, _ = unmask("\n".join(" ".join(s) for s in masked[ci]), slots_all[ci])
        fin = [s for s in slots_all[ci] if s.startswith("####")]
        if fin and not FINAL.search(text):
            text = text.rstrip() + "\n" + fin[-1]
        out[k] = text.strip()
    return out, {k: (origs[ci], masked[ci], slots_all[ci]) for ci, k in enumerate(keys)}


def unit_ok(src_u, tr_u):
    """A translated sentence is intact if it carries exactly the source's placeholders and exactly its bare numbers."""
    t = normalise(tr_u)
    if Counter(int(x) for x in PLACE.findall(src_u)) != Counter(int(x) for x in PLACE.findall(t)):
        return False
    return Counter(NUM.findall(PLACE.sub(" ", t))) == Counter(NUM.findall(PLACE.sub(" ", src_u)))


def mix(part1, part2):
    """Pass 3: per sentence take the pass-1 translation if intact, else the pass-2 one if intact, else pass 1. Where
    the two passes split a line into different sentences (a number ending a sentence is masked with its full stop
    in pass 1), the choice is made for the whole line."""
    (s1, t1, sl1), (s2, t2, sl2) = part1, part2
    if len(s1) != len(s2):
        return None
    lines = []
    for li in range(len(s1)):
        if len(s1[li]) == len(s2[li]):
            row = []
            for si in range(len(s1[li])):
                if unit_ok(s1[li][si], t1[li][si]) or not unit_ok(s2[li][si], t2[li][si]):
                    row.append(unmask(t1[li][si], sl1)[0])
                else:
                    row.append(unmask(t2[li][si], sl2)[0])
        elif all(map(unit_ok, s1[li], t1[li])) or not all(map(unit_ok, s2[li], t2[li])):
            row = [unmask(u, sl1)[0] for u in t1[li]]
        else:
            row = [unmask(u, sl2)[0] for u in t2[li]]
        lines.append(" ".join(row))
    text = "\n".join(lines)
    fin = [s for s in sl1 if s.startswith("####")]
    if fin and not FINAL.search(text):
        text = text.rstrip() + "\n" + fin[-1]
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--source", choices=SOURCES, required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--langs", default=None, help="comma list (default: the 50 non-English languages of coverage50.json)")
    ap.add_argument("--limit", type=int, default=0, help="problems per language (0 = all), for smoke tests")
    ap.add_argument("--resume", action="store_true", help="keep existing output and skip finished languages")
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sft_nllb_{a.source}_raw.jsonl"; fid_path = out_dir / f"nllb_{a.source}_fidelity.json"
    if a.langs:
        langs = a.langs.split(",")
    else:
        langs = [l for l in json.load(open(out_dir / "coverage50.json"))["languages"] if l != "en"]
    assert all(l in CODES for l in langs), langs
    if not a.resume:
        for p in (out_path, fid_path):
            if p.exists():
                p.unlink()
    fid = json.load(open(fid_path)) if fid_path.exists() else {}

    src = {}
    for line in open(SOURCES[a.source], encoding="utf-8"):
        r = json.loads(line)
        if r["lang"] == "en":
            src[r["id"].rsplit("_", 1)[1]] = r["completion"].strip()
    assert len(src) == 7473, len(src)
    prompts = defaultdict(dict)
    for line in open(ALL67, encoding="utf-8"):
        r = json.loads(line)
        if r["lang"] in langs:
            prompts[r["lang"]][r["id"].rsplit("_", 1)[1]] = r["prompt"]
    print(f"source={a.source}: {len(src)} English solutions; {len(langs)} languages; prompts for {len(prompts)}", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    print(f"model loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params", flush=True)

    keys = sorted(src, key=int)
    if a.limit:
        keys = keys[:a.limit]
    for lang in langs:
        if lang in fid:
            print(f"{lang}: already done, skipping", flush=True); continue
        torch.cuda.synchronize(); t0 = time.time()
        best, which = {}, {}
        p1, parts1 = run_pass(model, tok, lang, keys, src, a.batch, MASK)
        for k in keys:
            best[k] = p1[k]; which[k] = 1 if gate(lang, src[k], p1[k]) is None else 0
        retry = [k for k in keys if which[k] == 0]
        if retry:
            p2, parts2 = run_pass(model, tok, lang, retry, src, a.batch, MASK2)
            for k in retry:
                if gate(lang, src[k], p2[k]) is None:
                    best[k] = p2[k]; which[k] = 2; continue
                m = mix(parts1[k], parts2[k])
                if m is not None and gate(lang, src[k], m) is None:
                    best[k] = m; which[k] = 3
        stats = {"n": len(keys), "written": 0, "no_prompt": 0, "pass1_ok": sum(v == 1 for v in which.values()),
                 "pass2_ok": sum(v == 2 for v in which.values()), "pass3_ok": sum(v == 3 for v in which.values()),
                 "retried": len(retry)}
        with open(out_path, "a", encoding="utf-8") as h:
            for k in keys:
                pr = prompts[lang].get(k)
                if pr is None:
                    stats["no_prompt"] += 1; continue
                h.write(json.dumps({"id": f"train_{lang}_{k}", "lang": lang, "prompt": pr, "completion": " " + best[k], "pass": which[k]}, ensure_ascii=False) + "\n")
                stats["written"] += 1
        torch.cuda.synchronize(); dt = time.time() - t0
        stats["kept_pct"] = round(100 * (stats["pass1_ok"] + stats["pass2_ok"] + stats["pass3_ok"]) / len(keys), 1)
        stats["sec"] = round(dt, 1); stats["solutions_per_s"] = round(len(keys) / dt, 2)
        stats["sample"] = {"src": src[keys[0]], "out": best[keys[0]], "pass": which[keys[0]]}
        fid[lang] = stats
        json.dump(fid, open(fid_path, "w"), ensure_ascii=False, indent=1)
        print(f"{lang}: {stats['written']} rows in {dt:.0f}s; pass1 {stats['pass1_ok']} + pass2 {stats['pass2_ok']} + mix {stats['pass3_ok']} = {stats['kept_pct']}% pass the gate", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
