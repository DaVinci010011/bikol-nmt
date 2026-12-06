"""
error_analysis.py - Phase 4 Task 4.3: linguistic error analysis.

Picks the 50 worst fine-tuned test translations (lowest sentence chrF++, spread over all
six directions) and suggests an error category for each, using simple automatic checks:

  OOV              untranslated tokens: a source word copied into the output, or output words
                   never seen in the training data of the target language
  Morphological    output and reference contain the same word stem with a different affix
                   (e.g. nag-/ga-/mag-/-on/-an), the typical Bikol verbal-affix error
  Word order       output and reference use mostly the same words but in a different order
  Lexical / other  wrong or missing words that fit none of the above

The suggestions are only a starting point: each row is checked by hand against the reference, filling
`final_category` and `note`. Then run with --summarize to count the reviewed categories.

Run:
  python error_analysis.py                  # -> results/error_analysis.csv (to review)
  python error_analysis.py --summarize      # -> results/error_analysis_summary.md
"""
import argparse
import os
import re
from collections import Counter

import pandas as pd

import bikol_config as C

WORD = re.compile(r"[a-zñ]+(?:['-][a-zñ]+)*")
AFFIXES = ("nag", "mag", "ga", "na", "ma", "pag", "pa", "ka", "i", "in", "um", "ki", "mang", "nang", "pinag", "ipag")
SUFFIXES = ("on", "an", "hon", "han", "in", "ng")


def words(t):
    return WORD.findall(str(t).lower())


def stem(w):
    for p in sorted(AFFIXES, key=len, reverse=True):
        if w.startswith(p) and len(w) - len(p) >= 3:
            w = w[len(p):]
            break
    for s in sorted(SUFFIXES, key=len, reverse=True):
        if w.endswith(s) and len(w) - len(s) >= 3:
            w = w[:-len(s)]
            break
    return w


def train_vocab(data_dir):
    t = pd.read_csv(os.path.join(data_dir, "trilingual.csv"), dtype=str).fillna("")
    t = t[t.split == "train"]
    return {code: set(w for x in t[col] for w in words(x)) for code, (_, _, col) in C.LANGUAGES.items()}


def classify(src, ref, hyp, tgt_vocab, tgt_is_english):
    """Return (suggested category, evidence). Checks run from most to least specific."""
    hw, rw, sw = words(hyp), words(ref), set(words(src))
    reasons = []
    # 1. morphological: same stem, different affix (only for Bikol targets)
    if not tgt_is_english:
        hs = {w: stem(w) for w in hw if w not in rw}
        rs = {w: stem(w) for w in rw if w not in hw}
        pairs = [f"{h}~{r}" for h, s1 in hs.items() for r, s2 in rs.items() if s1 == s2 and len(s1) >= 3]
        if pairs:
            reasons.append(("Morphological / affix", ", ".join(pairs[:4])))
    # 2. word order: (almost) the same words, different sequence
    if hw and rw and hw != rw:
        shared = sum((Counter(hw) & Counter(rw)).values())
        common = Counter(hw) & Counter(rw)
        hseq = [w for w in hw if w in common]           # shared words, in output order
        rseq = [w for w in rw if w in common]           # shared words, in reference order
        if shared / max(len(rw), 1) >= 0.8 and shared / max(len(hw), 1) >= 0.8 and hseq != rseq:
            reasons.append(("Word order / syntax", f"{shared} of {len(rw)} words shared, different order"))
    # 3. OOV / untranslated: source word copied, or a word never seen in training for this language
    copied = [w for w in hw if w in sw and w not in rw and len(w) > 2]
    unseen = [w for w in hw if w not in tgt_vocab and w not in rw]
    if copied or unseen:
        reasons.append(("OOV / untranslated token", ", ".join(sorted(set(copied + unseen)))[:80]))
    if not reasons:
        reasons.append(("Lexical / other", "wrong or missing words"))
    return reasons[0][0], " | ".join(f"{k}: {v}" for k, v in reasons)


def build(a):
    """48 sentences = for each of the 6 directions, the 4 lowest-scoring translations (sentence chrF++)
    + 4 random partially-correct translations (chrF++ 35-65, fixed seed), so every error type can appear."""
    p = pd.read_csv(os.path.join(a.results_dir, "predictions_finetuned.csv"), dtype=str).fillna("")
    p["sentence_chrf"] = p.sentence_chrf.astype(float)
    p = p[p.hypothesis.str.strip() != p.reference.str.strip()]
    vocab = train_vocab(a.data_dir)
    code_of = {C.direction_name(s, t): (s, t) for s, t in C.DIRECTIONS}
    parts = []
    for s_, t_ in C.DIRECTIONS:
        d = C.direction_name(s_, t_)
        g = p[p.direction == d]
        low = g.sort_values("sentence_chrf").head(a.per_group).assign(sample="lowest chrF++")
        pool = g[(g.sentence_chrf >= 35) & (g.sentence_chrf <= 65)]
        mid = pool.sample(min(9, len(pool)), random_state=3).head(a.per_group)   # same picks as long as the pool has 9+
        parts += [low, mid.assign(sample="partially correct (chrF++ 35-65, random)")]
    sel = pd.concat(parts).reset_index(drop=True)
    cats, hints = [], []
    for r in sel.itertuples():
        src, tgt = code_of[r.direction]
        c, h = classify(r.source, r.reference, r.hypothesis, vocab[tgt], tgt == "eng_Latn")
        cats.append(c); hints.append(h)
    sel["suggested_category"], sel["evidence"] = cats, hints
    sel["final_category"], sel["note"] = sel.suggested_category, ""
    cols = ["sample", "direction", "sentence_id", "source", "reference", "hypothesis", "sentence_chrf",
            "suggested_category", "evidence", "final_category", "note"]
    out = os.path.join(a.results_dir, "error_analysis.csv")
    sel[cols].to_csv(out, index=False)
    print(f"{len(sel)} sentences written to {out} - review final_category by hand and add a note")
    print(sel.suggested_category.value_counts().to_string())


def summarize(a):
    e = pd.read_csv(os.path.join(a.results_dir, "error_analysis.csv"), dtype=str).fillna("")
    total = len(e)
    lines = [f"Error analysis of {total} mistranslated test sentences (fine-tuned model).", "",
             "| Error category | Sentences | Share |", "|---|---|---|"]
    for cat, n in e.final_category.value_counts().items():
        lines.append(f"| {cat} | {n} | {100 * n / total:.0f}% |")
    lines += ["", "| Direction | " + " | ".join(sorted(e.final_category.unique())) + " |",
              "|---|" + "---|" * e.final_category.nunique()]
    ct = pd.crosstab(e.direction, e.final_category)
    for d, row in ct.iterrows():
        lines.append(f"| {d} | " + " | ".join(str(row.get(c, 0)) for c in sorted(e.final_category.unique())) + " |")
    out = os.path.join(a.results_dir, "error_analysis_summary.md")
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--per_group", type=int, default=4, help="4 lowest + 4 partially correct per direction = 48 (instructions: 30-50)")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize(a) if a.summarize else build(a)
