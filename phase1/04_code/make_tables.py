"""make_tables.py - extra tables for the Phase 1 report (run after prepare_corpus.py)."""
import os, re, json, unicodedata
import pandas as pd
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
A = os.path.join(ROOT, "03_analysis")

# 1. What the cleaning changed (one row can have several kinds of change)
log = pd.read_csv(os.path.join(A, "cleaning_log.csv"), dtype=str).fillna("")
log = log[log.field == "translation"]
def kinds(b, a):
    k = []
    nb = unicodedata.normalize("NFD", b)
    if any(unicodedata.category(c) == "Mn" for c in nb if c not in "̃"): k.append("accent marks removed")
    if re.sub(r"\s+", " ", b).strip() != b: k.append("extra spaces removed")
    if b.strip() and a and b.strip()[-1] not in ".?!" and a[-1] in ".?!": k.append("end punctuation added")
    if b.strip()[:1].islower() and a[:1].isupper(): k.append("first letter capitalized")
    if any(c in b for c in "“”‘’…"): k.append("curly quotes/ellipsis normalized")
    if not k: k.append("other spacing/punctuation fix")
    return k
cnt = Counter(x for b, a in zip(log.before, log.after) for x in kinds(b, a))
pd.DataFrame(sorted(cnt.items(), key=lambda x: -x[1]), columns=["change", "translations"]).to_csv(
    os.path.join(A, "cleaning_summary.csv"), index=False)

# 2. Split sizes per category (both dialects share the same split)
v = pd.read_csv(os.path.join(ROOT, "01_corpus", "en_viracnon.csv"), dtype=str).fillna("")
cat = v.pivot_table(index="category", columns="split", values="sentence_id", aggfunc="count", fill_value=0)
cat = cat[["train", "val", "test"]]; cat["total"] = cat.sum(axis=1)
cat.loc["TOTAL"] = cat.sum(); cat.to_csv(os.path.join(A, "split_by_category.csv"))

# 3. Length statistics per split and language
def nw(t): return len(re.findall(r"[a-zñ]+(?:['-][a-zñ]+)*", str(t).lower()))
rows = []
for d in ("viracnon", "pandan"):
    df = pd.read_csv(os.path.join(ROOT, "01_corpus", f"en_{d}.csv"), dtype=str).fillna("")
    for s in ("train", "val", "test", "all"):
        part = df if s == "all" else df[df.split == s]
        for lang, col in (("English", "english"), (d.capitalize(), d)):
            if lang == "English" and d == "pandan": continue
            L = part[col].map(nw)
            rows.append([lang, s, len(part), round(L.mean(), 2), int(L.median()), int(L.min()), int(L.max())])
pd.DataFrame(rows, columns=["language", "split", "sentences", "mean_words", "median_words", "min_words", "max_words"]).to_csv(
    os.path.join(A, "length_by_split.csv"), index=False)

# 4. Most frequent words
def toks(series): return [w for t in series for w in re.findall(r"[a-zñ]+(?:['-][a-zñ]+)*", str(t).lower())]
p = pd.read_csv(os.path.join(ROOT, "01_corpus", "en_pandan.csv"), dtype=str).fillna("")
top = pd.DataFrame({
    "rank": range(1, 31),
    "viracnon": [f"{w} ({c})" for w, c in Counter(toks(v.viracnon)).most_common(30)],
    "pandan": [f"{w} ({c})" for w, c in Counter(toks(p.pandan)).most_common(30)],
    "english": [f"{w} ({c})" for w, c in Counter(toks(v.english)).most_common(30)]})
top.to_csv(os.path.join(A, "top_words.csv"), index=False)
s = json.load(open(os.path.join(A, "summary.json"), encoding="utf-8"))
pd.DataFrame({"rank": range(1, 31), "viracnon_only": s["distinct_words"]["Viracnon_only_top30"],
              "pandan_only": s["distinct_words"]["Pandan_only_top30"]}).to_csv(os.path.join(A, "distinct_words.csv"), index=False)
print(open(os.path.join(A, "cleaning_summary.csv")).read()); print(cat); print(pd.read_csv(os.path.join(A, "length_by_split.csv")).to_string()); print(top.head(12).to_string()); print(pd.read_csv(os.path.join(A,'distinct_words.csv')).head(12).to_string())
