"""
scripts/benchmark_api.py - end-to-end latency of the running web API (the < 300 ms target).

Sends test sentences one at a time to POST /api/v1/translate and reports the latency the
API itself measures (inference_latency_ms) and the full round trip, grouped by input length.

Run (API must be running: uvicorn app.main:app --port 8000):
  python scripts/benchmark_api.py                    # 20 sentences x 6 directions
Output: results/api_latency.csv, results/api_latency_table.md
"""
import argparse
import os
import platform
import sys
import time

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bikol_config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--per_direction", type=int, default=20)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--results_dir", default="results")
    a = ap.parse_args()
    health = requests.get(a.url + "/health", timeout=10).json()
    if health.get("status") != "ok":
        sys.exit(f"API not ready: {health}")
    test = pd.read_csv(os.path.join(a.data_dir, "trilingual.csv"), dtype=str).fillna("")
    test = test[test.split == "test"]
    rows = []
    requests.post(a.url + "/api/v1/translate", json={"source_text": "Good morning.", "source_lang": "eng_Latn",
                                                     "target_lang": "bcl_South"}, timeout=60)   # warm-up
    for src, tgt in C.DIRECTIONS:
        for text in list(test[C.LANGUAGES[src][2]])[:a.per_direction]:
            t0 = time.perf_counter()
            r = requests.post(a.url + "/api/v1/translate", json={"source_text": text, "source_lang": src, "target_lang": tgt,
                                    "use_memory": False},   # time the model, not the corpus lookup
                              timeout=60).json()
            rt = (time.perf_counter() - t0) * 1000
            rows.append({"direction": C.direction_name(src, tgt), "input_words": len(text.split()),
                         "inference_latency_ms": r["inference_latency_ms"], "round_trip_ms": round(rt, 1),
                         "confidence_score": r["confidence_score"]})
    df = pd.DataFrame(rows)
    os.makedirs(a.results_dir, exist_ok=True)
    df.to_csv(os.path.join(a.results_dir, "api_latency.csv"), index=False)
    df["length"] = pd.cut(df.input_words, [0, 4, 8, 12, 100], labels=["1-4 words", "5-8 words", "9-12 words", "13+ words"])
    g = df.groupby("length", observed=True).agg(n=("round_trip_ms", "size"), inf_mean=("inference_latency_ms", "mean"),
                                                inf_p95=("inference_latency_ms", lambda x: x.quantile(.95)),
                                                rt_mean=("round_trip_ms", "mean")).round(0)
    under = (df.inference_latency_ms < 300).mean() * 100
    lines = [f"Machine: {platform.processor() or platform.machine()} ({os.cpu_count()} CPU threads), backend: {health['backend']}, "
             f"beam size: {health.get('num_beams')}, vocabulary reduction: {'on' if health.get('vmap') else 'off'}", "",
             "| Input length | Requests | Mean inference ms | p95 inference ms | Mean round trip ms |", "|---|---|---|---|---|"]
    for k, r in g.iterrows():
        lines.append(f"| {k} | {int(r.n)} | {int(r.inf_mean)} | {int(r.inf_p95)} | {int(r.rt_mean)} |")
    lines.append(f"| **All** | {len(df)} | {df.inference_latency_ms.mean():.0f} | {df.inference_latency_ms.quantile(.95):.0f} | "
                 f"{df.round_trip_ms.mean():.0f} |")
    lines += ["", f"{under:.0f}% of requests finished inference in under 300 ms."]
    open(os.path.join(a.results_dir, "api_latency_table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
