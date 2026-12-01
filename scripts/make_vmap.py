"""
scripts/make_vmap.py - vocabulary reduction for faster CPU inference (CTranslate2 "vmap").

NLLB scores all ~256,000 word pieces at every decoding step, although English, Viracnon and Pandan
use only a few thousand. This writes outputs/ct2-bikol-int8/vmap.txt so the model only considers:
  * every word piece used in the TRAIN + VALIDATION sentences of the three languages (always allowed;
    test sentences are not used), plus the language tokens and special tokens
  * any word piece that appears in the input sentence (so names and numbers can still be copied)

  python scripts/make_vmap.py
Then compare speed and quality with:  python scripts/tune_decoding.py   (tests with and without vmap)
"""
import argparse
import os
import sys

import pandas as pd
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bikol_config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ct2_dir", default=os.path.join(ROOT, "outputs", "ct2-bikol-int8"))
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.ct2_dir, fix_mistral_regex=False)
    df = pd.read_csv(os.path.join(ROOT, "data", "trilingual.csv"), dtype=str).fillna("")
    df = df[df.split.isin(["train", "val"])]
    allowed = set(tok.all_special_tokens) | {C.nllb_code(k) for k in C.LANGUAGES}
    for _, (_, code, col) in C.LANGUAGES.items():
        tok.src_lang = code
        for text in df[col]:
            allowed.update(tok.convert_ids_to_tokens(tok(text).input_ids))
    # also allow common punctuation/number pieces
    for s in list(".,!?;:'\"()-0123456789") + ["▁" + d for d in "0123456789"]:
        if s in tok.get_vocab():
            allowed.add(s)
    vocab = tok.get_vocab()
    allowed = sorted(t for t in allowed if t in vocab)
    path = os.path.join(a.ct2_dir, "vmap.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t" + " ".join(allowed) + "\n")                 # empty source -> always allowed
        for t in sorted(vocab, key=vocab.get):                   # any input piece may be copied
            if t.strip() and "\t" not in t and " " not in t:
                f.write(f"{t}\t{t}\n")
    print(f"vmap written: {path}  ({len(allowed):,} always-allowed pieces of {len(vocab):,})")


if __name__ == "__main__":
    main()
