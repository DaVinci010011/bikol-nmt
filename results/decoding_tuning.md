Machine: Intel64 Family 6 Model 158 Stepping 10, GenuineIntel (12 CPU threads, 6 used); int8 CTranslate2; 40 test sentences x 6 directions, one at a time.

| Beam size | Vocabulary reduction | chrF++ | BLEU | Mean ms | p95 ms | Under 300 ms |
|---|---|---|---|---|---|---|
| 1 | off | 44.33 | 21.88 | 267 | 425 | 67% |
| 2 | off | 45.19 | 22.55 | 372 | 653 | 39% |
| 4 | off | 45.50 | 23.13 | 442 | 693 | 15% |
| 1 | on | 31.63 | 11.79 | 174 | 781 | 90% |
| 2 | on | 33.47 | 13.91 | 166 | 435 | 94% |
| 4 | on | 33.72 | 14.27 | 209 | 440 | 92% |

Chosen for the web app: beam size 2, vmap off (fastest setting within 1 chrF++ point of beam 4 without vmap).
