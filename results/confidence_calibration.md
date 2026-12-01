Confidence score vs translation quality on the 1,320 fine-tuned test translations (6 directions x 220).

| Confidence band | Translations | Mean sentence chrF++ | Poor translations (chrF++ < 30) |
|---|---|---|---|
| low (< 0.50) | 221 | 29.6 | 53% |
| medium (0.50-0.70) | 633 | 40.3 | 30% |
| high (>= 0.70) | 466 | 60.1 | 14% |

Spearman correlation between confidence and sentence chrF++: 0.53. The confidence score separates good from poor
translations, but not perfectly, so the interface shows the band and a warning instead of the raw number alone.
