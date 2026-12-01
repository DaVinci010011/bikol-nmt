Tokenizer: NLLB-200 SentencePiece (256k shared vocabulary). Tokens include the language token and </s>.

| Language | Words / sentence | Tokens / sentence | Fertility (tokens per word) | Words split into 3+ pieces | Unknown tokens | Longest sentence (tokens) |
|---|---|---|---|---|---|---|
| English | 6.68 | 10.57 | 1.28 | 1.9% | 0 | 21 |
| Viracnon | 6.91 | 12.91 | 1.58 | 8.3% | 0 | 31 |
| Pandan Bikol | 6.83 | 12.70 | 1.57 | 8.3% | 0 | 28 |

MAX_LENGTH = 128 tokens, so no training sentence is truncated (longest: 31 tokens).
