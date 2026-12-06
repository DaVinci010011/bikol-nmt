"""
scripts/tune_decoding.py - choose the beam size for the web app (speed vs quality on a laptop CPU).

Translates the first N test sentences of every direction with the int8 model using beam sizes
1, 2 and 4, with and without vocabulary reduction (vmap, see make_vmap.py), one sentence at a time
(like the API), and reports chrF++ / BLEU and latency.

  python scripts/tune_decoding.py              # N = 40 per direction (240 sentences, ~5 minutes)
Output: results/decoding_tuning.md  (the web app then uses the chosen setting automatically)
"""
import argparse
import os
import platform
import statistics
import sys

import pandas as pd
from sacrebleu.metrics import BLEU, CHRF

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bikol_config as C  # noqa: E402
from bikol_translator import Translator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ct2_dir", default=os.path.join(ROOT, "outputs", "ct2-bikol-int8"))
    ap.add_argument("--per_direction", type=int, default=40)
    ap.add_argument("--beams", default="1,2,4")
    a = ap.parse_args()
    test = pd.read_csv(os.path.join(ROOT, "data", "trilingual.csv"), dtype=str).fillna("")
    test = test[test.split == "test"].head(a.per_direction)
    import os as _os
    from bikol_translator import physical_cores
    tr = Translator("ct2", ct2_dir=a.ct2_dir, use_vmap=True)
    has_vmap = tr.use_vmap
    tr.translate(["Good morning."], "eng_Latn", "bcl_South", batch_size=1)        # warm-up
    rows = []
    for vmap in ([False, True] if has_vmap else [False]):
        tr.use_vmap = vmap
        for beams in [int(b) for b in a.beams.split(",")]:
            tr.num_beams = beams
            hyps, refs, ms = [], [], []
            for src, tgt in C.DIRECTIONS:
                for s_, r_ in zip(test[C.LANGUAGES[src][2]], test[C.LANGUAGES[tgt][2]]):
                    o = tr.translate([s_], src, tgt, batch_size=1)[0]
                    hyps.append(o["text"]); refs.append(r_); ms.append(o["latency_ms"])
            rows.append({"beams": beams, "vmap": vmap, "chrF++": CHRF(word_order=2).corpus_score(hyps, [refs]).score,
                         "BLEU": BLEU().corpus_score(hyps, [refs]).score, "mean_ms": statistics.mean(ms),
                         "p95_ms": sorted(ms)[int(0.95 * (len(ms) - 1))],
                         "under_300": 100 * sum(m < 300 for m in ms) / len(ms)})
            r = rows[-1]
            print(f"beam {beams} vmap {'on ' if vmap else 'off'}: chrF++ {r['chrF++']:.2f}  BLEU {r['BLEU']:.2f}  "
                  f"mean {r['mean_ms']:.0f} ms  p95 {r['p95_ms']:.0f} ms  under 300 ms: {r['under_300']:.0f}%")
    best4 = next((r for r in rows if r["beams"] == 4 and not r["vmap"]), rows[-1])
    # fastest setting that keeps chrF++ within 1 point of beam 4
    ok = [r for r in rows if best4["chrF++"] - r["chrF++"] <= 1.0]
    pick = min(ok, key=lambda r: r["mean_ms"])
    lines = [f"Machine: {platform.processor() or platform.machine()} ({os.cpu_count()} CPU threads, {physical_cores()} used); "
             f"int8 CTranslate2; "
             f"{len(test)} test sentences x 6 directions, one at a time.", "",
             "| Beam size | Vocabulary reduction | chrF++ | BLEU | Mean ms | p95 ms | Under 300 ms |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['beams']} | {'on' if r['vmap'] else 'off'} | {r['chrF++']:.2f} | {r['BLEU']:.2f} | {r['mean_ms']:.0f} | "
                     f"{r['p95_ms']:.0f} | {r['under_300']:.0f}% |")
    lines += ["", f"Chosen for the web app: beam size {pick['beams']}, vmap {'on' if pick['vmap'] else 'off'} "
              "(fastest setting within 1 chrF++ point of beam 4 without vmap)."]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    open(os.path.join(ROOT, "results", "decoding_tuning.md"), "w").write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
