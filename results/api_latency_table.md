Machine: Intel64 Family 6 Model 158 Stepping 10, GenuineIntel (12 CPU threads), backend: ct2, beam size: 2

| Input length | Requests | Mean inference ms | p95 inference ms | Mean round trip ms |
|---|---|---|---|---|
| 1-4 words | 30 | 342 | 477 | 390 |
| 5-8 words | 54 | 433 | 586 | 453 |
| 9-12 words | 30 | 558 | 787 | 565 |
| 13+ words | 6 | 670 | 804 | 677 |
| **All** | 120 | 453 | 737 | 476 |

10% of requests finished inference in under 300 ms.
