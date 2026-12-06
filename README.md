# Low-Resource Neural Machine Translation for Northern & Southern Catanduanes Bikol

Translation between **English**, **Viracnon** (Southern Catanduanes Bikol) and **Pandan Bikol** (Northern Catanduanes Bikol),
built by fine-tuning Meta's **NLLB-200-distilled-600M** with **LoRA** (parameter-efficient fine-tuning) on a new
3,000-pair parallel corpus collected from native speakers, served through a **FastAPI** REST API and a **Bootstrap 5** web interface, with an extra **Gradio** demo.

**Team:** Mark Angelo T. Perlas · Ernesto J. Araojo Jr. · Mario T. Icaranom · Franz Adriel T. Castilla

```
[ Input text ] -> FastAPI middleware (POST /api/v1/translate) -> NLLB-200 + LoRA adapter (CTranslate2 int8)
              -> translated text + confidence score + latency -> Bootstrap web UI (copy, report inaccurate translation -> SQLite)
```

## Results

<!-- RESULTS:START -->
**Links:** LoRA adapter → [huggingface.co/GeekJabberwocky/bikol-nmt-lora](https://huggingface.co/GeekJabberwocky/bikol-nmt-lora) ·
int8 web-app model → [huggingface.co/GeekJabberwocky/bikol-nmt-ct2-int8](https://huggingface.co/GeekJabberwocky/bikol-nmt-ct2-int8) ·
code → [github.com/DaVinci010011/bikol-nmt](https://github.com/DaVinci010011/bikol-nmt)

**Test split (220 sentences per direction), zero-shot NLLB-200 baseline vs our LoRA fine-tuned model**

| Direction | BLEU base | BLEU fine-tuned | chrF++ base | chrF++ fine-tuned | TER base | TER fine-tuned |
|---|---|---|---|---|---|---|
| English → Viracnon | 4.70 | **14.73** | 28.57 | **39.87** | 97.16 | **73.61** |
| Viracnon → English | 14.47 | **35.83** | 35.03 | **53.93** | 83.36 | **49.09** |
| English → Pandan | 0.94 | **15.54** | 24.11 | **43.10** | 103.28 | **70.06** |
| Pandan → English | 18.56 | **40.78** | 40.33 | **58.35** | 78.74 | **46.01** |
| Viracnon → Pandan | 0.89 | **13.91** | 21.78 | **41.17** | 108.72 | **79.20** |
| Pandan → Viracnon | 3.28 | **13.49** | 25.73 | **38.93** | 97.50 | **75.85** |
| **Average** | 7.14 | **22.38** | 29.26 | **45.89** | 94.79 | **65.64** |

BLEU and chrF++: higher is better; TER: lower is better. Fine-tuning improves every direction on every metric
(average +15.2 BLEU, +16.6 chrF++, −29.2 TER).

**Training:** 20 epochs on a Colab T4 (23 min); 2,359,296 trainable parameters (0.38% of 617M); best validation loss 2.078
at epoch 17 (checkpoint kept); adapter 9.46 MB. See `results/loss_curve.png` and `results/training_log.csv`.

**Latency (T4 GPU, PyTorch, beam 4, one sentence per call):** mean 226 ms (1–8 tokens: 172 ms; 17–24 tokens: 290 ms);
full table in `results/latency_table.md`.

**Latency (laptop CPU, int8 web app, beam 1, 120 requests through the API):** mean 286 ms inference (301 ms round trip),
61% of requests under 300 ms; 1–4 words 220 ms, 13+ words 441 ms. Run `scripts/benchmark_api.py` to measure your machine
(writes `results/api_latency_table.md`).
<!-- RESULTS:END -->

## Repository structure

| Path | What it is |
|---|---|
| `data/` | Phase 1 corpus: `trilingual.csv` (1,500 English–Viracnon–Pandan records with `split`) and the six train/val/test files |
| `phase1/` | Phase 1 corpus pipeline: data cleaning code (`04_code/prepare_corpus.py`), raw anonymised data, analysis |
| `bikol_config.py` | Language codes, directions, LoRA and training settings (one place for all settings) |
| `train.py` | LoRA fine-tuning of NLLB-200 (Tasks 2.1–2.3) |
| `export_model.py` | Merge adapter + int8 quantization with CTranslate2 (Task 2.4) |
| `bikol_translator.py` | Translation + confidence score, used by evaluation and the API |
| `evaluate.py` | BLEU / chrF++ / TER for zero-shot baseline vs fine-tuned, latency by token length (Tasks 4.1–4.2) |
| `error_analysis.py` | Picks 48 mistranslated test sentences and suggests OOV / affix / word-order categories (Task 4.3) |
| `app/main.py` | FastAPI service: `POST /api/v1/translate`, feedback endpoints (Task 3.1) |
| `app/static/index.html` | Bootstrap 5 side-by-side translator with copy buttons and *Report Inaccurate Translation* (Task 3.2) |
| `app/gradio_ui.py` | The same translator built with Gradio, served at `/gradio` (same model and feedback database) |
| `main.py` | Entry point for the API (`uvicorn main:app`); the API code is in `app/main.py` |
| `scripts/download_model.py` | Downloads the trained int8 model and adapter from the Hugging Face Hub (no training needed) |
| `scripts/gradio_share.py` | Temporary public link to the Gradio demo |
| `scripts/make_vmap.py`, `scripts/tune_decoding.py` | Faster CPU inference: vocabulary reduction and beam-size choice |
| `scripts/tokenization_stats.py` | How the NLLB tokenizer splits English, Viracnon and Pandan |
| `scripts/benchmark_api.py` | End-to-end latency of the running API |
| `notebooks/Phase2_Train_Evaluate_Colab.ipynb` | Runs training, evaluation, error analysis and export on a free Colab T4 GPU |
| `results/` | Metrics, predictions, loss curve, latency and error-analysis tables |

## Languages and codes

NLLB-200 has no code for Catanduanes Bikol, so each dialect re-uses the token of a close language that NLLB already knows;
the LoRA adapter teaches the model that this token now means our dialect. The API uses the codes from the project instructions.

| API code | Language | Token inside the model | Why |
|---|---|---|---|
| `eng_Latn` | English | `eng_Latn` | – |
| `bcl_South` | Viracnon (Southern Catanduanes Bikol) | `tgl_Latn` | Closest Central Philippine language in NLLB (~46% of Viracnon words also in a Tagalog list) |
| `bcl_North` | Pandan Bikol (Northern Catanduanes Bikol) | `war_Latn` | Waray shares Pandan forms such as *baray/balay* "house", *ardaw/adlaw* "day" |

One adapter covers six directions: en→vir, vir→en, en→pan, pan→en, vir→pan, pan→vir.

## 1. Setup

```bash
git clone <this repository> bikol-nmt && cd bikol-nmt
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # laptop (Colab already has PyTorch)
pip install -r requirements.txt
```
Python 3.10 or newer. Training needs a GPU: it was run on Google Colab (T4) with Colab's own PyTorch. (In a local test
with the newest CPU-only PyTorch 2.15, training stopped with a "does not require grad" error after an evaluation step;
it did not occur on Colab, so train on Colab/GPU.) The web app runs on a normal laptop CPU without training:
`python scripts/download_model.py` fetches the trained model.

## 2. Data (Phase 1)

`data/trilingual.csv` holds 1,500 English sentences with validated Viracnon and Pandan translations (3,000 pairs),
split 70/15/15 (1,052 / 228 / 220) with zero leakage, the same split for both dialects. Sourcing, validation, cleaning
and vocabulary analysis are documented in the Phase 1 report; the cleaning code is `phase1/04_code/prepare_corpus.py`
(`python phase1/04_code/prepare_corpus.py` rebuilds the corpus from `phase1/05_raw_data/`).

**Tokenization.** NLLB-200's SentencePiece tokenizer (shared 256k vocabulary) is used for all three languages, with
the language token added by the tokenizer (`src_lang`/`tgt_lang`). `python scripts/tokenization_stats.py` reports words and
tokens per sentence, fertility (tokens per word), unknown tokens and the longest sentence → `results/tokenization_stats.md`.

## 3. Training (`train.py`)

Easiest: open `notebooks/Phase2_Train_Evaluate_Colab.ipynb` in Google Colab (Runtime → T4 GPU) and run the cells.
Or on any GPU machine:
```bash
python train.py                                     # adapter -> outputs/lora-bikol, logs -> results/
python train.py --hub_repo <hf-user>/bikol-nmt-lora # also upload the adapter to the Hugging Face Hub
```

| Setting | Value | Project requirement |
|---|---|---|
| Base model | `facebook/nllb-200-distilled-600M` | NLLB-200 / mBART-50 / mT5 |
| PEFT method | LoRA, base weights frozen | LoRA |
| Target modules | `q_proj`, `v_proj` | attention projections q_proj, v_proj |
| Rank r / alpha / dropout | 16 / 32 / 0.05 | r ∈ [8,16], α ∈ [16,32], dropout 0.05 |
| Learning rate | 3e-4 | 3e-4 |
| Optimizer / schedule | AdamW, linear decay with 6% warmup | AdamW, linear decay with warmup |
| Epochs | 20, validation loss every epoch, best epoch kept | 15–30, monitor train vs val loss |
| Batch size / max length | 16 / 128 tokens | – |
| Training examples | 1,052 sentences × 6 directions = 6,312 | – |

Outputs: `outputs/lora-bikol/` (adapter, ~9 MB), `results/training_log.csv`, `results/loss_curve.png`, `results/training_summary.json`.

## 4. Evaluation (`evaluate.py`, `error_analysis.py`)

```bash
python evaluate.py           # baseline vs fine-tuned on the 220-sentence test split, all 6 directions
python error_analysis.py     # results/error_analysis.csv: 48 worst translations + suggested category
# each row's suggested category was reviewed and corrected by hand (final_category, note), then:
python error_analysis.py --summarize
```
Metrics use SacreBLEU: BLEU, chrF++ (`word_order=2`) and TER. Latency is measured one sentence at a time (as in the API)
and grouped by input length in tokens.

## 5. Export and quantization (`export_model.py`)

```bash
python export_model.py       # merge LoRA into the base model -> CTranslate2 int8 -> outputs/ct2-bikol-int8 (~600 MB)
```
int8 quantization makes CPU inference several times faster with almost no quality loss, which is how the web app
meets the < 300 ms latency target on a laptop.

## 6. Web API and interface

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000  (Gradio version: /gradio, interactive API docs: /docs)
```
The API loads `outputs/ct2-bikol-int8` if it exists; otherwise it loads the base model + `outputs/lora-bikol` with PyTorch
(`BIKOL_BACKEND=hf`, `BIKOL_ADAPTER=<folder or hub id>` to choose explicitly).

**POST /api/v1/translate**
```json
{ "source_text": "Anoha na? Hain ka maduman?", "source_lang": "bcl_North", "target_lang": "eng_Latn" }
```
```json
{ "status": "success", "translated_text": "...", "confidence_score": 0.81, "inference_latency_ms": 142 }
```
`confidence_score` is the geometric mean of the probabilities of the generated tokens (0–1);
`inference_latency_ms` is the model time for the request. Extra fields: `source` (`model` or `translation_memory`),
`confidence_label` (high ≥ 0.70, medium 0.50–0.70, low < 0.50 — thresholds from `results/confidence_calibration.md`),
`warning` and `unknown_words`.

**Safeguards (`app/guard.py`).** The model always translates, but the user is told how far to trust the result:
1. *Translation memory* — if the input is one of the 1,500 validated corpus sentences (ignoring case and punctuation),
   the validated human translation is returned and marked "Verified". Send `"use_memory": false` to force the model.
   All reported BLEU/chrF++/TER scores come from the model alone (`evaluate.py` does not use the memory).
2. *Unknown words* — warns when at least half of the words never appeared in the training data.
3. *Wrong source language* — warns when the text looks like another language than the one selected.
4. *Low confidence* — warns below 0.50, where about half of the test translations were poor. Errors return `{"status": "error", "message": ...}` with
HTTP 400 (bad language/empty/too long), 422 (malformed body) or 503 (model not loaded).

**POST /api/v1/feedback** – used by the *Report Inaccurate Translation* button; stores source, output, the user's
correction and comment in SQLite (`app/feedback.db`, table `feedback`) for future retraining. `GET /api/v1/feedback` lists them.
Other endpoints: `GET /api/v1/languages`, `GET /health`.

Web interface (`app/static/index.html`, Bootstrap 5 served locally): language dropdowns, swap button, side-by-side
input/output, real-time translation while typing (can be switched off), copy-to-clipboard buttons, confidence and latency
badges, warnings, Ctrl+Enter shortcut, and the *Report Inaccurate Translation* form.

Measure live latency: `python scripts/benchmark_api.py` → `results/api_latency_table.md`.

**Speed vs quality on a laptop.** `python scripts/make_vmap.py` writes a vocabulary-reduction file (only word pieces
used in the train/validation sentences, plus any piece of the input, may be generated). `python scripts/tune_decoding.py` then
translates test sentences with beam sizes 1, 2 and 4, with and without that reduction, on the CPU, and picks the fastest
setting within 1 chrF++ point of beam 4 (`results/decoding_tuning.md`). CTranslate2 uses the physical CPU cores
(override with `BIKOL_THREADS`). The API uses that
beam size automatically (override with the `BIKOL_BEAMS` environment variable); `/health` shows the value in use.
The official BLEU/chrF++/TER results above use beam 4.

On our laptop the rule picked beam 2 (329 ms mean through the API). For the live demo we start the server with
beam 1 (286 ms mean, 1.2 chrF++ lower than beam 4):
```powershell
$env:BIKOL_BEAMS=1
python -m uvicorn main:app --port 8000
```

**Gradio version.** The same server also serves a Gradio interface at `http://127.0.0.1:8000/gradio`
(`app/gradio_ui.py`), using the same model, API logic and SQLite feedback table. The Bootstrap page remains the main interface
required by the project instructions; Gradio is an additional demo.

**Run on any laptop without training.** `python scripts/download_model.py` downloads the trained int8 model and
adapter from the Hugging Face Hub into `outputs/`; then start the app with `uvicorn app.main:app --port 8000`.

**Temporary public link.** `python scripts/gradio_share.py` serves the Gradio demo at a public `https://….gradio.live`
address (valid while the program runs, up to one week). (A permanent Hugging Face Space would need a paid plan.)

## 7. Reproducibility

Fixed seed 42 for the data split and training; the split is frozen in `phase1/05_raw_data/split_assignment.csv`.
All settings live in `bikol_config.py`. Every result file in `results/` is produced by the scripts above.

## Limitations

1,500 sentences per dialect is small for neural MT; rare words and long or formal sentences remain hard. Spelling varies
between speakers. Each dialect re-uses another language's NLLB token, so the base model's Tagalog/Waray knowledge can leak
into outputs (visible in the error analysis).
