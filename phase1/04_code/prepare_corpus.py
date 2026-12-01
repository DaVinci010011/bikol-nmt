"""
prepare_corpus.py — Phase 1 corpus pipeline (Tasks 1.1–1.4)
Catanduanes Bikol NMT Project (English ↔ Viracnon, English ↔ Pandan)

WHAT IT DOES
  1. Loads the English sentence bank and the collected translations.
  2. Cleans and normalizes the text (Task 1.2).
  3. Keeps one main translation per sentence per dialect, plus alternatives.
  4. Splits into Train 70% / Validation 15% / Test 15% with zero leakage (Task 1.3).
  5. Runs the baseline vocabulary analysis (Task 1.4).
  6. Writes clean CSV files, a cleaning log, charts, and a report.

HOW TO RUN (from the 04_code folder)
  python prepare_corpus.py
  Reads ../05_raw_data (Sentences.csv, Responses.csv, Spelling.csv, split_assignment.csv)
  and writes ../01_corpus, ../02_splits and ../03_analysis.

REQUIREMENTS
  pip install pandas matplotlib wordfreq
"""

import csv
import html
import json
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")                      # draw charts without a screen
import matplotlib.pyplot as plt
import pandas as pd

# ============================== SETTINGS ==============================
HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "..", "05_raw_data")
OUT_DIR = os.path.join(HERE, "..")
SPLIT_FILE = os.path.join(RAW_DIR, "split_assignment.csv")   # frozen split (created once, seed 42)
DIALECTS = ["Viracnon", "Pandan"]
RANDOM_SEED = 42                           # fixed seed = the same split every run
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
INCLUDE_STATUSES = {"APPROVED", "CORRECTED", "PENDING", "UNSURE"}   # only REJECTED is left out
STRIP_DIACRITICS = True                    # á→a, è→e (keeps ñ), for consistent spelling
TAGALOG_WORDLIST_SIZE = 30000              # reference list for vocabulary overlap
# =====================================================================


# ---------------------------------------------------------------------
# 1. CLEANING (Task 1.2)
# ---------------------------------------------------------------------
QUOTE_MAP = {"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "`": "'",
             "–": "-", "—": "-", "…": "...", " ": " "}


def strip_diacritics(text):
    """Remove accent marks (á, è, ô) but keep ñ/Ñ, which is a real letter."""
    out = []
    for ch in text:
        if ch in "ñÑ":
            out.append(ch)
            continue
        decomposed = unicodedata.normalize("NFD", ch)
        out.append("".join(c for c in decomposed if unicodedata.category(c) != "Mn"))
    return unicodedata.normalize("NFC", "".join(out))


def clean_text(text, strip_marks=False):
    """Standard cleaning applied to every sentence. Returns the cleaned text."""
    text = str(text or "")
    text = html.unescape(text)                                  # &amp; → &
    text = re.sub(r"<[^>]+>", " ", text)                       # remove HTML tags
    text = unicodedata.normalize("NFC", text)
    text = "".join(QUOTE_MAP.get(c, c) for c in text)          # curly quotes → straight
    text = "".join(c for c in text                             # remove invisible/control chars
                   if unicodedata.category(c)[0] != "C" or c in "\t\n")
    text = text.lstrip("'")                                     # spreadsheet safety apostrophe
    if strip_marks:
        text = strip_diacritics(text)
    text = re.sub(r"\s+", " ", text).strip()                   # one space between words
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)              # no space before punctuation
    text = re.sub(r"([,.!?;:])(?=[A-Za-zÑñ])", r"\1 ", text)  # one space after punctuation
    text = re.sub(r"([!?.])\1+", r"\1", text)                  # "!!!" → "!"
    if text:
        text = text[0].upper() + text[1:]                      # capital first letter
    return text


def match_end_punctuation(target, english):
    """If the translation has no ending mark, copy the English one (. ? !)."""
    if target and target[-1] not in ".?!" and english and english[-1] in ".?!":
        return target + english[-1]
    return target


def load_spelling_map(path):
    """Spelling.csv: variant → standard spelling, per dialect (or Both)."""
    mapping = {d: {} for d in DIALECTS}
    if not os.path.exists(path):
        return mapping
    df = pd.read_csv(path, dtype=str).fillna("")
    for _, row in df.iterrows():
        variant = row.iloc[0].strip().lower()
        standard = row.iloc[1].strip()
        dialect = row.iloc[2].strip()
        if not variant or not standard:
            continue
        for d in (DIALECTS if dialect in ("Both", "") else [dialect]):
            if d in mapping:
                mapping[d][variant] = standard
    return mapping


def apply_spelling(text, mapping):
    """Replace whole words using the team's spelling guide (keeps capital letters)."""
    if not mapping:
        return text

    def fix(match):
        word = match.group(0)
        std = mapping.get(word.lower())
        if std is None:
            return word
        return std[0].upper() + std[1:] if word[0].isupper() else std
    return re.sub(r"[A-Za-zÑñ'-]+", fix, text)


# ---------------------------------------------------------------------
# 2. TOKENIZING FOR ANALYSIS
# ---------------------------------------------------------------------
def words(text):
    """Lowercase word tokens (letters, ñ, apostrophes, hyphens inside words)."""
    return re.findall(r"[a-zñ]+(?:['-][a-zñ]+)*", str(text).lower())


# ---------------------------------------------------------------------
# 3. LOAD DATA
# ---------------------------------------------------------------------
def load_inputs():
    sentences = pd.read_csv(os.path.join(RAW_DIR, "Sentences.csv"), dtype=str).fillna("")
    responses = pd.read_csv(os.path.join(RAW_DIR, "Responses.csv"), dtype=str).fillna("")
    sentences.columns = [c.strip().lower() for c in sentences.columns]
    responses.columns = [c.strip().lower() for c in responses.columns]
    sentences = sentences[sentences["active"].str.upper().isin(["TRUE", "1", "YES"])]
    if "group_id" not in sentences.columns:
        sentences["group_id"] = ""
    for col in ("alternative", "accepted_alternatives"):
        if col not in responses.columns:
            responses[col] = ""
    return sentences, responses


# ---------------------------------------------------------------------
# 4. BUILD THE CORPUS (one main translation per sentence per dialect)
# ---------------------------------------------------------------------
def build_corpus(sentences, responses, spelling, log):
    bank = {r.sentence_id: r for r in sentences.itertuples()}
    # Lower = better. Validator-approved first, then not-unsure, then earliest.
    status_rank = {"APPROVED": 0, "CORRECTED": 0, "PENDING": 1, "UNSURE": 2}
    picked = {d: {} for d in DIALECTS}          # dialect → sentence_id → record
    extras = {d: defaultdict(list) for d in DIALECTS}
    counts = Counter()

    # Earliest first. response_id holds the exact time (T261121-102354-...); fall back to sheet order.
    responses = responses.assign(_order=responses.response_id.str.extract(r"T(\d{6}-\d{6})", expand=False)
                                 .fillna(""), _row=range(len(responses)))
    responses = responses.sort_values(["_order", "_row"], kind="stable")
    for r in responses.itertuples():
        counts["responses_total"] += 1
        sid, dialect, status = r.sentence_id.strip(), r.dialect.strip(), r.status.strip().upper()
        if dialect not in DIALECTS:
            counts["dropped_unknown_dialect"] += 1
            continue
        if status not in INCLUDE_STATUSES:
            counts[f"dropped_status_{status or 'BLANK'}"] += 1
            continue
        if sid not in bank:
            counts["dropped_inactive_or_unknown_sentence"] += 1
            continue

        raw_text = r.final_translation if status in ("APPROVED", "CORRECTED") and r.final_translation.strip() \
            else r.translation
        # The English the translator actually saw is the reference for this pair.
        english = clean_text(r.english or bank[sid].english)
        if clean_text(bank[sid].english) != english:
            counts["english_changed_after_translation"] += 1
            log.append([sid, dialect, "english", bank[sid].english, english,
                        "kept the English the translator saw"])

        target = clean_text(raw_text, strip_marks=STRIP_DIACRITICS)
        target = apply_spelling(target, spelling[dialect])
        target = match_end_punctuation(target, english)
        if target != raw_text:
            log.append([sid, dialect, "translation", raw_text, target, "cleaned/normalized"])
        if not target:
            counts["dropped_empty_after_cleaning"] += 1
            continue

        alt = apply_spelling(clean_text(r.alternative, strip_marks=STRIP_DIACRITICS), spelling[dialect])
        alt = match_end_punctuation(alt, english) if alt else ""

        if status == "UNSURE":
            counts["unsure_responses"] += 1
        record = {"sentence_id": sid, "english": english, "target": target,
                  "status": status, "translator": r.translator,
                  "rank": status_rank[status],
                  # Validated sentences: only the versions the validator ticked "also correct".
                  "accepted": [match_end_punctuation(apply_spelling(clean_text(a, strip_marks=STRIP_DIACRITICS),
                                                                     spelling[dialect]), english)
                               for a in str(r.accepted_alternatives).split(" || ") if a.strip()]}
        current = picked[dialect].get(sid)
        if current is None or record["rank"] < current["rank"]:
            if current is not None:
                extras[dialect][sid].append(current["target"])
                counts["extra_translation_kept_as_alternative"] += 1
            picked[dialect][sid] = record
        else:
            extras[dialect][sid].append(target)
            counts["extra_translation_kept_as_alternative"] += 1
        if alt and alt.lower() != target.lower():
            extras[dialect][sid].append(alt)
        # Validator picked the "other way to say it" as main: keep the original answer as an alternative.
        if status == "APPROVED" and r.final_translation.strip() and r.final_translation.strip() != r.translation.strip():
            orig = apply_spelling(clean_text(r.translation, strip_marks=STRIP_DIACRITICS), spelling[dialect])
            orig = match_end_punctuation(orig, english)
            if orig and orig.lower() != target.lower():
                extras[dialect][sid].append(orig)

    # Attach alternatives (unique, not equal to the main translation)
    for d in DIALECTS:
        for sid, rec in picked[d].items():
            seen, alts = {rec["target"].lower()}, []
            validated = rec["status"] in ("APPROVED", "CORRECTED")
            if validated:
                counts["validated_sentences"] += 1
            for a in (rec["accepted"] if validated else extras[d][sid]):
                if a and a.lower() not in seen:
                    seen.add(a.lower())
                    alts.append(a)
            rec["alternatives"] = " || ".join(alts)
    return picked, counts


# ---------------------------------------------------------------------
# 5. SPLIT 70/15/15 WITH ZERO LEAKAGE (Task 1.3)
# ---------------------------------------------------------------------
def assign_splits(sentences):
    """
    The split is decided on the WHOLE sentence bank, by "unit":
      - sentences with a group_id (e.g. G07 = 3 tense forms) stay together,
      - every other sentence is its own unit.
    Units are shuffled with a fixed seed inside each category (stratified),
    so both dialects share exactly the same split and it never changes
    when more translations arrive.
    """
    rng = random.Random(RANDOM_SEED)
    units_by_cat = defaultdict(dict)
    for r in sentences.itertuples():
        unit = r.group_id.strip() or r.sentence_id
        units_by_cat[r.category].setdefault(unit, []).append(r.sentence_id)

    split_of = {}
    for cat in sorted(units_by_cat):
        units = sorted(units_by_cat[cat])
        rng.shuffle(units)
        total = sum(len(units_by_cat[cat][u]) for u in units)
        filled = Counter()
        for u in units:
            size = len(units_by_cat[cat][u])
            # put the unit in the split that is furthest below its target share
            need = {s: SPLIT_RATIOS[s] * total - filled[s] for s in SPLIT_RATIOS}
            chosen = max(need, key=need.get)
            filled[chosen] += size
            for sid in units_by_cat[cat][u]:
                split_of[sid] = chosen
    return split_of


def load_frozen_split(sentences):
    """
    The split was created ONCE with assign_splits() (seed 42, stratified by category,
    tense groups kept together) and then frozen in split_assignment.csv, so every
    later run gives exactly the same train/val/test sentences. During that one-time
    step, groups containing a translation that had been flagged for extra review
    were placed in train, so val/test hold only directly typed respondent translations.
    """
    if not os.path.exists(SPLIT_FILE):
        return assign_splits(sentences)
    frozen = pd.read_csv(SPLIT_FILE, dtype=str).fillna("")
    split_of = dict(zip(frozen.sentence_id, frozen.split))
    missing = [s for s in sentences.sentence_id if s not in split_of]
    if missing:
        raise ValueError(f"{len(missing)} sentences are missing from split_assignment.csv")
    return split_of


def leakage_report(df_by_dialect, split_of, sentences):
    """Checks that nothing in train appears in val/test."""
    report = {}
    unit_splits = defaultdict(set)
    for r in sentences.itertuples():
        unit_splits[r.group_id.strip() or r.sentence_id].add(split_of[r.sentence_id])
    report["units_in_more_than_one_split"] = sum(1 for s in unit_splits.values() if len(s) > 1)
    for d, df in df_by_dialect.items():
        for side in ("english", "target"):
            norm = df.assign(_n=df[side].str.lower().str.replace(r"[^\wñ ]", "", regex=True).str.strip())
            train = set(norm[norm.split == "train"]._n)
            evals = norm[norm.split != "train"]
            report[f"{d}_{side}_exact_overlap_train_vs_eval"] = int(evals._n.isin(train).sum())
    return report


# ---------------------------------------------------------------------
# 6. VOCABULARY ANALYSIS (Task 1.4)
# ---------------------------------------------------------------------
def text_stats(texts):
    toks = [w for t in texts for w in words(t)]
    lengths = [len(words(t)) for t in texts]
    types = set(toks)
    s = pd.Series(lengths) if lengths else pd.Series([0])
    return {
        "sentences": len(texts), "tokens": len(toks), "types": len(types),
        "ttr": round(len(types) / len(toks), 4) if toks else 0,
        "mean_len": round(float(s.mean()), 2), "median_len": float(s.median()),
        "min_len": int(s.min()), "max_len": int(s.max()),
        "_types": types, "_tokens": toks, "_lengths": lengths,
    }


def moving_ttr(tokens, window=500):
    """Average TTR over fixed-size windows (fair when corpus sizes differ)."""
    if len(tokens) < window:
        return None
    vals = [len(set(tokens[i:i + window])) / window
            for i in range(0, len(tokens) - window + 1, window // 2)]
    return round(sum(vals) / len(vals), 4)


def overlap(types_a, ref_types, tokens_a):
    if not types_a:
        return {"type_overlap": 0, "token_coverage": 0}
    shared = types_a & ref_types
    covered = sum(1 for t in tokens_a if t in ref_types)
    return {"type_overlap": round(len(shared) / len(types_a), 4),
            "token_coverage": round(covered / len(tokens_a), 4) if tokens_a else 0,
            "shared_types": len(shared)}


def vocabulary_analysis(df_by_dialect, trilingual, out_dir):
    from wordfreq import top_n_list
    tagalog = set(w.lower() for w in top_n_list("fil", TAGALOG_WORDLIST_SIZE))

    stats = {}
    all_english = pd.concat([df.english for df in df_by_dialect.values()]).drop_duplicates()
    sets = {"English": all_english.tolist()}
    for d, df in df_by_dialect.items():
        sets[d] = df.target.tolist()
    for name, texts in sets.items():
        stats[name] = text_stats(texts)
        stats[name]["mattr_500"] = moving_ttr(stats[name]["_tokens"])

    # Fair comparison: the same sentence IDs in both dialects
    fair = {}
    if len(trilingual):
        for d in DIALECTS:
            fair[d] = text_stats(trilingual[d].tolist())

    # Overlap with Tagalog and between the two dialects
    over = {}
    for d in DIALECTS:
        over[f"{d}_vs_Tagalog"] = overlap(stats[d]["_types"], tagalog, stats[d]["_tokens"])
    v, p = stats["Viracnon"]["_types"], stats["Pandan"]["_types"]
    over["Viracnon_vs_Pandan"] = {
        "shared_types": len(v & p),
        "jaccard": round(len(v & p) / len(v | p), 4) if (v | p) else 0,
        "viracnon_types_also_in_pandan": round(len(v & p) / len(v), 4) if v else 0,
        "pandan_types_also_in_viracnon": round(len(v & p) / len(p), 4) if p else 0,
    }
    if len(trilingual):
        fv, fp = fair["Viracnon"]["_types"], fair["Pandan"]["_types"]
        over["Viracnon_vs_Pandan_same_sentences"] = {
            "sentences": len(trilingual),
            "jaccard": round(len(fv & fp) / len(fv | fp), 4) if (fv | fp) else 0}

    # Top words unique to each dialect (useful for the glossary and the defense)
    distinct = {}
    cv, cp = Counter(stats["Viracnon"]["_tokens"]), Counter(stats["Pandan"]["_tokens"])
    distinct["Viracnon_only_top30"] = [w for w, _ in cv.most_common() if w not in cp][:30]
    distinct["Pandan_only_top30"] = [w for w, _ in cp.most_common() if w not in cv][:30]

    # Chart: sentence length distribution
    plt.figure(figsize=(8, 4.5))
    bins = range(0, 26)
    for name, color in (("English", "#555555"), ("Viracnon", "#17766f"), ("Pandan", "#c0792b")):
        if stats[name]["_lengths"]:
            plt.hist(stats[name]["_lengths"], bins=bins, alpha=0.55, label=name, color=color)
    plt.xlabel("Sentence length (words)")
    plt.ylabel("Number of sentences")
    plt.title("Sentence length distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "length_distribution.png"), dpi=150)
    plt.close()

    clean = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    return ({k: clean(v) for k, v in stats.items()},
            {k: clean(v) for k, v in fair.items()}, over, distinct)


# ---------------------------------------------------------------------
# 7. MAIN
# ---------------------------------------------------------------------
def main():
    for sub in ("01_corpus", "02_splits", "03_analysis"):
        os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)

    sentences, responses = load_inputs()
    spelling = load_spelling_map(os.path.join(RAW_DIR, "Spelling.csv"))
    log = []
    picked, counts = build_corpus(sentences, responses, spelling, log)
    split_of = load_frozen_split(sentences)
    meta = {r.sentence_id: r for r in sentences.itertuples()}

    # --- per-dialect corpus files ---
    df_by_dialect = {}
    for d in DIALECTS:
        rows = []
        for sid in sorted(picked[d]):
            rec, m = picked[d][sid], meta[sid]
            rows.append({"sentence_id": sid, "group_id": m.group_id, "category": m.category,
                         "split": split_of[sid], "english": rec["english"], "target": rec["target"],
                         "alternatives": rec["alternatives"], "status": rec["status"]})
        df = pd.DataFrame(rows, columns=["sentence_id", "group_id", "category", "split", "english",
                                         "target", "alternatives", "status"])
        df_by_dialect[d] = df
        df.rename(columns={"target": d.lower()}).to_csv(
            os.path.join(OUT_DIR, "01_corpus", f"en_{d.lower()}.csv"), index=False)
        for s in SPLIT_RATIOS:
            part = df[df.split == s][["sentence_id", "english", "target", "alternatives"]]
            part.rename(columns={"target": d.lower()}).to_csv(
                os.path.join(OUT_DIR, "02_splits", f"{d.lower()}_{s}.csv"), index=False)

    # --- trilingual file (sentences translated in BOTH dialects) ---
    v = df_by_dialect["Viracnon"].set_index("sentence_id")
    p = df_by_dialect["Pandan"].set_index("sentence_id")
    common = sorted(set(v.index) & set(p.index))
    trilingual = pd.DataFrame({
        "sentence_id": common,
        "category": [v.loc[s, "category"] for s in common],
        "split": [v.loc[s, "split"] for s in common],
        "english": [v.loc[s, "english"] for s in common],
        "Viracnon": [v.loc[s, "target"] for s in common],
        "Pandan": [p.loc[s, "target"] for s in common],
    })
    trilingual.to_csv(os.path.join(OUT_DIR, "01_corpus", "trilingual.csv"), index=False)

    # --- cleaning log ---
    with open(os.path.join(OUT_DIR, "03_analysis", "cleaning_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sentence_id", "dialect", "field", "before", "after", "reason"])
        w.writerows(log)

    # --- analysis ---
    leak = leakage_report(df_by_dialect, split_of, sentences)
    stats, fair, over, distinct = vocabulary_analysis(df_by_dialect, trilingual,
                                                      os.path.join(OUT_DIR, "03_analysis"))
    split_counts = {d: df.split.value_counts().reindex(list(SPLIT_RATIOS), fill_value=0).to_dict()
                    for d, df in df_by_dialect.items()}
    bank_split = Counter(split_of.values())

    summary = {"counts": dict(counts), "pairs": {d: len(df) for d, df in df_by_dialect.items()},
               "total_pairs": sum(len(df) for df in df_by_dialect.values()),
               "trilingual_records": len(trilingual), "split_counts": split_counts,
               "main_flags": {d: {"approved": int((df.status == "APPROVED").sum()),
                                  "corrected": int((df.status == "CORRECTED").sum()),
                                  "with_alternatives": int((df.alternatives != "").sum())}
                              for d, df in df_by_dialect.items()},
               "bank_split_counts": dict(bank_split), "leakage": leak, "stats": stats,
               "same_sentence_stats": fair, "overlap": over, "distinct_words": distinct,
               "settings": {"seed": RANDOM_SEED, "ratios": SPLIT_RATIOS,
                            "included_statuses": sorted(INCLUDE_STATUSES),
                            "strip_diacritics": STRIP_DIACRITICS,
                            "tagalog_reference": f"wordfreq 'fil' top {TAGALOG_WORDLIST_SIZE}"}}
    with open(os.path.join(OUT_DIR, "03_analysis", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # --- short printout ---
    print(f"Pairs: {summary['pairs']}  total={summary['total_pairs']}  "
          f"trilingual={summary['trilingual_records']}")
    print("Split (pairs):", split_counts)
    print("Leakage:", leak)
    print("Validation:", summary["main_flags"])
    for name in ("English", "Viracnon", "Pandan"):
        s = stats[name]
        print(f"{name:9s} sents={s['sentences']:5d} tokens={s['tokens']:6d} types={s['types']:5d} "
              f"TTR={s['ttr']:.3f} MATTR500={s['mattr_500']} meanLen={s['mean_len']}")
    print("Overlap:", json.dumps(over))
    print("Outputs written to", OUT_DIR)


if __name__ == "__main__":
    main()
