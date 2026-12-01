Device: cuda; beam size 4; one sentence per call (as in the API).

| Input length (tokens) | Sentences | Mean ms | Median ms | p95 ms | Mean output tokens | ms per output token |
|---|---|---|---|---|---|---|
| 1-8 | 60 | 172.0 | 167.4 | 231.4 | 8.2 | 21.0 |
| 9-12 | 72 | 225.6 | 196.3 | 307.8 | 11.3 | 19.9 |
| 13-16 | 84 | 247.7 | 238.9 | 338.5 | 13.2 | 18.7 |
| 17-24 | 24 | 290.1 | 271.5 | 401.1 | 16.2 | 17.9 |
| **All** | 240 | 226.4 | 213.1 | 337.6 | 11.7 | 19.4 |
