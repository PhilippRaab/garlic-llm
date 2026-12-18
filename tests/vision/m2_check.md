## M2 check 2026-11-29 00:03: Q4 file vs fp reference (cos > 0.995)

- shapes: grid (1, 28, 28), 196 tokens, cosine per token min 0.53835 mean 0.93530, relative error 0.3771, 38 s -> FAIL
- sign: grid (1, 20, 36), 180 tokens, cosine per token min 0.60883 mean 0.93310, relative error 0.4246, 39 s -> FAIL
- tall: grid (1, 24, 16), 96 tokens, cosine per token min 0.74938 mean 0.94303, relative error 0.3884, 29 s -> FAIL

RESULT: FAIL

## M2 check 2026-11-29 00:20: q8i file vs fp reference (cosine mean >= 0.999, p1 >= 0.995)

- shapes: grid (1, 28, 28), 196 tokens, cosine per token min 0.96514 p1 0.99773 mean 0.99959, relative error 0.0268, 20 s -> PASS
- sign: grid (1, 20, 36), 180 tokens, cosine per token min 0.99216 p1 0.99813 mean 0.99973, relative error 0.0178, 19 s -> PASS
- tall: grid (1, 24, 16), 96 tokens, cosine per token min 0.99606 p1 0.99766 mean 0.99972, relative error 0.0265, 10 s -> PASS

RESULT: PASS

