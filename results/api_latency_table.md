Machine: Intel64 Family 6 Model 158 Stepping 10, GenuineIntel (12 CPU threads), backend: ct2, beam size: 2, vocabulary reduction: off

| Input length | Requests | Mean inference ms | p95 inference ms | Mean round trip ms |
|---|---|---|---|---|
| 1-4 words | 30 | 240 | 343 | 250 |
| 5-8 words | 54 | 319 | 527 | 336 |
| 9-12 words | 30 | 401 | 560 | 417 |
| 13+ words | 6 | 499 | 620 | 517 |
| **All** | 120 | 329 | 544 | 344 |

46% of requests finished inference in under 300 ms.
