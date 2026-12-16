# SGF retrieval benchmark

Backend: `fastembed` · seed `42` · 2026-12-14T14:43:37

| Tokens | Messages | Needles | Recall@1 | Recall@4 | MRR | p50 ms | DB MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7,293 | 32 | 4 | 1.00 | 1.00 | 1.00 | 6.33 | 0.3 |
| 31,352 | 131 | 10 | 1.00 | 1.00 | 1.00 | 6.82 | 0.9 |
| 129,340 | 524 | 24 | 1.00 | 1.00 | 1.00 | 6.61 | 3.3 |
| 534,972 | 2,097 | 24 | 1.00 | 1.00 | 1.00 | 6.34 | 15.7 |
| 1,076,861 | 4,194 | 24 | 1.00 | 1.00 | 1.00 | 5.59 | 26.6 |
| 4,325,957 | 16,777 | 24 | 1.00 | 1.00 | 1.00 | 6.45 | 93.4 |

## End-to-end answers (local model)

| Tokens | Questions | SGF | No memory |
|---:|---:|---:|---:|
| 32,768 | 6 | 100% | 17% |
| 1,048,576 | 6 | 100% | 17% |
| 4,194,304 | 6 | 100% | 17% |

Facts are unique and planted outside the literal recent window. `No memory` sends only the question to the same model.
