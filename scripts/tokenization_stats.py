"""
scripts/tokenization_stats.py - how the NLLB-200 SentencePiece tokenizer splits each language
(rubric: "systematic tokenization").

For English, Viracnon and Pandan (all 1,500 corpus sentences) it reports:
  words per sentence, subword tokens per sentence (with the language and end tokens),
  fertility (subword tokens per word - higher means the tokenizer knows the language less well),
  share of words split into 3+ pieces, unknown (<unk>) tokens, and the longest tokenized sentence
  (to check that MAX_LENGTH = 128 never truncates a training example).

  python scripts/tokenization_stats.py          # uses the tokenizer in outputs/lora-bikol (or the Hub model)
Output: results/tokenization_stats.md
"""
import os
import re
import sys

import pandas as pd
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bikol_config as C  # noqa: E402

WORD = re.compile(r"[^\W_]+(?:['-][^\W_]+)*")


def main():
    local = os.path.join(ROOT, "outputs", "lora-bikol")
    tok = AutoTokenizer.from_pretrained(local if os.path.exists(os.path.join(local, "tokenizer_config.json")) else C.BASE_MODEL)
    df = pd.read_csv(os.path.join(ROOT, "data", "trilingual.csv"), dtype=str).fillna("")
    rows = []
    for _, (name, code, col) in C.LANGUAGES.items():
        tok.src_lang = code
        n_words = n_tok = n_unk = split3 = longest = 0
        total_words = 0
        for text in df[col]:
            ids = tok(text).input_ids
            words = WORD.findall(text)
            n_words += len(words)
            n_tok += len(ids)
            n_unk += sum(i == tok.unk_token_id for i in ids)
            longest = max(longest, len(ids))
            for w in words:
                total_words += 1
                split3 += len(tok.tokenize(w)) >= 3
        content = n_tok - 2 * len(df)                     # without the language token and </s>
        rows.append({"language": name.split(" (")[0], "sentences": len(df),
                     "words / sentence": n_words / len(df), "tokens / sentence": n_tok / len(df),
                     "fertility (tokens per word)": content / max(n_words, 1),
                     "words split into 3+ pieces": 100 * split3 / max(total_words, 1),
                     "unknown tokens": n_unk, "longest (tokens)": longest})
    t = pd.DataFrame(rows)
    lines = ["Tokenizer: NLLB-200 SentencePiece (256k shared vocabulary). Tokens include the language token and </s>.", "",
             "| Language | Words / sentence | Tokens / sentence | Fertility (tokens per word) | Words split into 3+ pieces | Unknown tokens | Longest sentence (tokens) |",
             "|---|---|---|---|---|---|---|"]
    for r in t.itertuples(index=False):
        lines.append(f"| {r[0]} | {r[2]:.2f} | {r[3]:.2f} | {r[4]:.2f} | {r[5]:.1f}% | {r[6]} | {r[7]} |")
    lines += ["", f"MAX_LENGTH = {C.MAX_LENGTH} tokens, so no training sentence is truncated "
              f"(longest: {int(t['longest (tokens)'].max())} tokens)." if t['longest (tokens)'].max() <= C.MAX_LENGTH
              else f"WARNING: some sentences exceed MAX_LENGTH = {C.MAX_LENGTH} tokens."]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    open(os.path.join(ROOT, "results", "tokenization_stats.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
