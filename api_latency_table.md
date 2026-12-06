Machine: Intel64 Family 6 Model 158 Stepping 10, GenuineIntel (12 CPU threads), backend: ct2, beam size: 1, vocabulary reduction: off

| Input length | Requests | Mean inference ms | p95 inference ms | Mean round trip ms |
|---|---|---|---|---|
| 1-4 words | 30 | 220 | 319 | 232 |
| 5-8 words | 54 | 272 | 358 | 288 |
| 9-12 words | 30 | 346 | 485 | 361 |
| 13+ words | 6 | 441 | 534 | 460 |
| **All** | 120 | 286 | 449 | 301 |

61% of requests finished inference in under 300 ms.
