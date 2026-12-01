| Direction | BLEU base | BLEU fine-tuned | chrF++ base | chrF++ fine-tuned | TER base | TER fine-tuned |
|---|---|---|---|---|---|---|
| en-vir | 4.70 | **14.73** | 28.57 | **39.87** | 97.16 | **73.61** |
| vir-en | 14.47 | **35.83** | 35.03 | **53.93** | 83.36 | **49.09** |
| en-pan | 0.94 | **15.54** | 24.11 | **43.10** | 103.28 | **70.06** |
| pan-en | 18.56 | **40.78** | 40.33 | **58.35** | 78.74 | **46.01** |
| vir-pan | 0.89 | **13.91** | 21.78 | **41.17** | 108.72 | **79.20** |
| pan-vir | 3.28 | **13.49** | 25.73 | **38.93** | 97.50 | **75.85** |
| average | 7.14 | **22.38** | 29.26 | **45.89** | 94.79 | **65.64** |

BLEU and chrF++: higher is better. TER (edit rate): lower is better. Test split: 220 sentences per direction.
