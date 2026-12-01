"""
evaluate.py - Phase 4 Tasks 4.1 and 4.2 + latency analysis.

Translates the held-out TEST split (220 sentences x 6 directions) with
  1. the zero-shot baseline  (NLLB-200 600M, no fine-tuning)
  2. the fine-tuned LoRA model
and reports BLEU (SacreBLEU), chrF++ and TER for every direction.
Then measures inference latency per input length (in tokens).

Run (after train.py):
  python evaluate.py                                   # both models, all directions
  python evaluate.py --adapter USER/bikol-nmt-lora     # adapter from the Hugging Face Hub
Outputs (results/):
  metrics.csv, metrics_table.md         baseline vs fine-tuned, per direction + average
  predictions_baseline.csv, predictions_finetuned.csv   every test sentence with its translation
  latency.csv, latency_table.md         inference time by input token length
"""
import argparse
import json
import os
import statistics
import time

import pandas as pd
from sacrebleu.metrics import BLEU, CHRF, TER

import bikol_config as C
from bikol_translator import Translator


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default=C.BASE_MODEL)
    p.add_argument("--adapter", default="outputs/lora-bikol")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--split", default="test")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--skip_baseline", action="store_true")
    p.add_argument("--latency_per_direction", type=int, default=40, help="sentences per direction timed one at a time")
    p.add_argument("--max_rows", type=int, default=None, help="for quick tests only")
    return p.parse_args()


def load_test(data_dir, split, max_rows):
    df = pd.read_csv(os.path.join(data_dir, "trilingual.csv"), dtype=str).fillna("")
    df = df[df.split == split].reset_index(drop=True)
    return df.head(max_rows) if max_rows else df


def score(hyps, refs):
    return {"BLEU": round(BLEU().corpus_score(hyps, [refs]).score, 2),
            "chrF++": round(CHRF(word_order=2).corpus_score(hyps, [refs]).score, 2),
            "TER": round(TER().corpus_score(hyps, [refs]).score, 2)}


def run_model(name, translator, test, batch_size):
    rows, metrics = [], []
    chrf_s = CHRF(word_order=2)
    for src, tgt in C.DIRECTIONS:
        s_col, t_col = C.LANGUAGES[src][2], C.LANGUAGES[tgt][2]
        srcs, refs = list(test[s_col]), list(test[t_col])
        t0 = time.time()
        outs = translator.translate(srcs, src, tgt, batch_size=batch_size)
        hyps = [o["text"] for o in outs]
        m = score(hyps, refs)
        d = C.direction_name(src, tgt)
        metrics.append({"model": name, "direction": d, "sentences": len(srcs), **m})
        print(f"{name:10s} {d:8s} BLEU {m['BLEU']:6.2f}  chrF++ {m['chrF++']:6.2f}  TER {m['TER']:6.2f}  ({time.time() - t0:.0f}s)")
        for sid, s, r, o in zip(test.sentence_id, srcs, refs, outs):
            rows.append({"model": name, "direction": d, "sentence_id": sid, "source": s, "reference": r,
                         "hypothesis": o["text"], "sentence_chrf": round(chrf_s.sentence_score(o["text"], [r]).score, 2),
                         "confidence": o["confidence"]})
    avg = {k: round(statistics.mean(m[k] for m in metrics), 2) for k in ("BLEU", "chrF++", "TER")}
    metrics.append({"model": name, "direction": "average", "sentences": sum(m["sentences"] for m in metrics), **avg})
    return pd.DataFrame(rows), pd.DataFrame(metrics)


def comparison_table(m, n):
    base = m[m.model == "baseline"].set_index("direction")
    ft = m[m.model == "finetuned"].set_index("direction")
    lines = ["| Direction | BLEU base | BLEU fine-tuned | chrF++ base | chrF++ fine-tuned | TER base | TER fine-tuned |",
             "|---|---|---|---|---|---|---|"]
    for d in ft.index:
        b = base.loc[d] if d in base.index else None
        f = ft.loc[d]
        cell = lambda k: (f"{b[k]:.2f}" if b is not None else "-")
        lines.append(f"| {d} | {cell('BLEU')} | **{f['BLEU']:.2f}** | {cell('chrF++')} | **{f['chrF++']:.2f}** | "
                     f"{cell('TER')} | **{f['TER']:.2f}** |")
    lines.append("")
    lines.append(f"BLEU and chrF++: higher is better. TER (edit rate): lower is better. Test split: {n} sentences per direction.")
    return "\n".join(lines)


def latency(translator, test, n_per_dir):
    """Time single-sentence translation (batch size 1, like the API) and group by input token length."""
    translator.translate(["Good morning."], "eng_Latn", "bcl_South", batch_size=1)   # warm-up
    rows = []
    for src, tgt in C.DIRECTIONS:
        s_col = C.LANGUAGES[src][2]
        for text in list(test[s_col])[:n_per_dir]:
            n_in = translator.count_tokens(text, src)
            o = translator.translate([text], src, tgt, batch_size=1)[0]
            n_out = translator.count_tokens(o["text"], tgt) if o["text"] else 1
            rows.append({"direction": C.direction_name(src, tgt), "input_tokens": n_in, "output_tokens": n_out,
                         "latency_ms": o["latency_ms"]})
    df = pd.DataFrame(rows)
    bins = [0, 8, 12, 16, 24, 1000]
    labels = ["1-8", "9-12", "13-16", "17-24", "25+"]
    df["length_bucket"] = pd.cut(df.input_tokens, bins=bins, labels=labels)
    tab = df.groupby("length_bucket", observed=True).agg(
        sentences=("latency_ms", "size"), mean_ms=("latency_ms", "mean"), median_ms=("latency_ms", "median"),
        p95_ms=("latency_ms", lambda x: x.quantile(0.95)), mean_output_tokens=("output_tokens", "mean")).reset_index()
    tab["ms_per_output_token"] = tab.mean_ms / tab.mean_output_tokens
    return df, tab.round(1)


def main():
    a = parse_args()
    os.makedirs(a.results_dir, exist_ok=True)
    test = load_test(a.data_dir, a.split, a.max_rows)
    print(f"{len(test)} {a.split} sentences x {len(C.DIRECTIONS)} directions")
    all_m = []
    if not a.skip_baseline:
        base = Translator("hf", base_model=a.base_model, adapter=None)
        preds, m = run_model("baseline", base, test, a.batch_size)
        preds.to_csv(os.path.join(a.results_dir, "predictions_baseline.csv"), index=False)
        all_m.append(m)
        del base
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
    ft = Translator("hf", base_model=a.base_model, adapter=a.adapter)
    preds, m = run_model("finetuned", ft, test, a.batch_size)
    preds.to_csv(os.path.join(a.results_dir, "predictions_finetuned.csv"), index=False)
    all_m.append(m)
    metrics = pd.concat(all_m, ignore_index=True)
    metrics.to_csv(os.path.join(a.results_dir, "metrics.csv"), index=False)
    md = comparison_table(metrics, len(test))
    open(os.path.join(a.results_dir, "metrics_table.md"), "w").write(md + "\n")
    print("\n" + md)

    lat_rows, lat = latency(ft, test, a.latency_per_direction)
    lat_rows.to_csv(os.path.join(a.results_dir, "latency_raw.csv"), index=False)
    lat.to_csv(os.path.join(a.results_dir, "latency.csv"), index=False)
    device = ft.device if hasattr(ft, "device") else "cpu"
    md_lat = [f"Device: {device}; beam size {C.NUM_BEAMS}; one sentence per call (as in the API).", "",
              "| Input length (tokens) | Sentences | Mean ms | Median ms | p95 ms | Mean output tokens | ms per output token |",
              "|---|---|---|---|---|---|---|"]
    for r in lat.itertuples():
        md_lat.append(f"| {r.length_bucket} | {r.sentences} | {r.mean_ms} | {r.median_ms} | {r.p95_ms} | "
                      f"{r.mean_output_tokens} | {r.ms_per_output_token} |")
    md_lat.append(f"| **All** | {len(lat_rows)} | {lat_rows.latency_ms.mean():.1f} | {lat_rows.latency_ms.median():.1f} | "
                  f"{lat_rows.latency_ms.quantile(0.95):.1f} | {lat_rows.output_tokens.mean():.1f} | "
                  f"{(lat_rows.latency_ms.mean() / lat_rows.output_tokens.mean()):.1f} |")
    open(os.path.join(a.results_dir, "latency_table.md"), "w").write("\n".join(md_lat) + "\n")
    print("\n" + "\n".join(md_lat))
    json.dump({"device": device, "split": a.split, "sentences": len(test)},
              open(os.path.join(a.results_dir, "evaluation_info.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
