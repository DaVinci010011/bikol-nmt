# Phase 1 — Parallel Corpus: English ↔ Viracnon / Pandan Bikol (Catanduanes)

**Report:** `Phase1_Corpus_Report.pdf` (same content in `Phase1_Corpus_Report.docx`)

| | Viracnon | Pandan | Total |
|---|---|---|---|
| Sentence pairs | 1,500 | 1,500 | **3,000** |
| Train / Val / Test | 1,052 / 228 / 220 | 1,052 / 228 / 220 | 2,104 / 456 / 440 |
| Validated by native speakers | 1,500 | 1,500 | 3,000 |
| Leakage between splits | 0 | 0 | 0 |

## Folders
- `01_corpus/` – full corpus: `en_viracnon.csv`, `en_pandan.csv`, `trilingual.csv` (English–Viracnon–Pandan)
- `02_splits/` – ready-to-train files: `{viracnon,pandan}_{train,val,test}.csv` (columns: sentence_id, english, target, alternatives)
- `03_analysis/` – cleaning log and summary, split by category, length statistics, TTR/overlap summary (`summary.json`), top and distinctive words, `length_distribution.png`
- `04_code/` – `prepare_corpus.py` (cleaning, split, leakage check, vocabulary analysis) and `make_tables.py` (report tables)
- `05_raw_data/` – English sentence bank, anonymised validated responses, spelling guide, frozen split assignment

## Reproduce
```
pip install pandas matplotlib wordfreq
python 04_code/prepare_corpus.py
python 04_code/make_tables.py
```
All outputs in 01–03 are regenerated from `05_raw_data/` and match the report.

Encoding: UTF-8. `alternatives` lists other validator-accepted translations separated by ` || `.
Split: 70/15/15, stratified by category, tense groups kept together, seed 42, frozen in `split_assignment.csv`.
