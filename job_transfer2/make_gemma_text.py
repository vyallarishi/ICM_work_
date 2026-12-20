"""Rebuilds our text-only Gemma from google/gemma-3-12b-pt: the language-model tensors are copied byte for byte under their new names,
in the layout of our file headers (gemma_text/*.header); the vision part is left out. Standard library only.  python3 make_gemma_text.py <src> <dst>"""
import json, struct, sys, shutil
from pathlib import Path
src, dst, here = Path(sys.argv[1]), Path(sys.argv[2]), Path(__file__).resolve().parent / "gemma_text"
wm = json.load(open(src / "model.safetensors.index.json"))["weight_map"]; heads = {}
def head(name):
    if name not in heads:
        with open(src / name, "rb") as f: n = struct.unpack("<Q", f.read(8))[0]; heads[name] = (json.loads(f.read(n)), 8 + n)
    return heads[name]
tmp = dst.with_name(dst.name + ".partial"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
for hf in sorted(here.glob("*.header")):
    raw = hf.read_bytes(); want = json.loads(raw[8:]); want.pop("__metadata__", None); pos = 0
    with open(tmp / hf.name[:-len(".header")], "wb") as out:
        out.write(raw)
        for k, t in sorted(want.items(), key=lambda x: x[1]["data_offsets"][0]):
            old = "language_model." + k; h, base = head(wm[old]); s = h[old]; a, b = t["data_offsets"]; c, d = s["data_offsets"]
            assert a == pos and b - a == d - c and s["shape"] == t["shape"] and s["dtype"] == t["dtype"], k
            with open(src / wm[old], "rb") as f:
                f.seek(base + c); left = d - c
                while left:
                    x = f.read(min(left, 1 << 24)); assert x, k; out.write(x); left -= len(x)
            pos = b
    print("written", hf.name[:-len(".header")], flush=True)
for f in ("config.json", "model.safetensors.index.json"): shutil.copy(here / f, tmp / f)
for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "generation_config.json"): shutil.copy(src / f, tmp / f)
tmp.rename(dst)
