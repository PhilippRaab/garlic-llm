## shapes (214 prompt tokens, grid [1, 28, 28])

- greedy 32 tokens: IDENTICAL
- hf : 'This image displays a simple, geometric design on a solid **blue background**.\n\nThe composition features two distinct shapes:\n\n1.  **A red circle**'
- ref: 'This image displays a simple, geometric design on a solid **blue background**.\n\nThe composition features two distinct shapes:\n\n1.  **A red circle**'
- smallest top1-top2 logit margin: hf 0.25, ref 0.25
- seconds: prefill 297, per token 63.4 (disk offload, --max-cpu 2GiB)

## sign (198 prompt tokens, grid [1, 20, 36])

- greedy 32 tokens: DIFFER from token 14
- hf : 'This is a simple, stylized illustration of a **road sign** displaying the text **“PS4”**.\n\n### Key elements:\n- **Background**: A'
- ref: 'This is a simple, stylized illustration of a **road sign** set against a solid **light green background**.\n\nThe sign itself is rectangular with a **'
- smallest top1-top2 logit margin: hf 0.00, ref 0.12
- seconds: prefill 252, per token 64.5 (disk offload, --max-cpu 2GiB)

- note: "token 14" is 0-based (the 15th token). There hf's top1/top2 logits tie exactly in bf16 (margin 0.00: hf picks 27034); ref picks 716 by 0.125 (one bf16 step). Tokens 1-14 match, with margins within one step of each other.

## tall (114 prompt tokens, grid [1, 24, 16])

- greedy 32 tokens: IDENTICAL
- hf : 'This image features a bold, geometric composition centered around a large, solid **orange triangle** with a thin black outline. The triangle is oriented with its base horizontal'
- ref: 'This image features a bold, geometric composition centered around a large, solid **orange triangle** with a thin black outline. The triangle is oriented with its base horizontal'
- smallest top1-top2 logit margin: hf 0.00, ref 0.00
- seconds: prefill 182, per token 64.5 (disk offload, --max-cpu 2GiB)

## sign (198 prompt tokens, grid [1, 20, 36])

- greedy 32 tokens: DIFFER from token 14
- hf : 'This is a simple, stylized illustration of a **road sign** displaying the text **“PS4”**.\n\n### Key elements:\n- **Background**: A'
- ref: 'This is a simple, stylized illustration of a **road sign** set against a solid **light green background**.\n\nThe sign itself is rectangular with a **'
- hf32: 'This is a simple, stylized illustration of a **road sign** set against a solid **light green background**.\n\nThe sign itself is rectangular with a **' (same as hf for the first 14 tokens, as ref for the first 32; smallest margin 0.12)
- smallest top1-top2 logit margin: hf 0.00, ref 0.12
- seconds: prefill 252, per token 64.5 (disk offload, --max-cpu 2GiB)

## shapes (214 prompt tokens, grid [1, 28, 28])

- greedy 32 tokens: IDENTICAL
- hf : 'This image displays a simple, geometric design on a solid **blue background**.\n\nThe composition features two distinct shapes:\n\n1.  **A red circle**'
- ref: 'This image displays a simple, geometric design on a solid **blue background**.\n\nThe composition features two distinct shapes:\n\n1.  **A red circle**'
- q8 : 'This image displays a simple, geometric design on a solid **blue background**.\n\nThe composition features two distinct shapes:\n\n1.  **A red circle**' (same as hf for the first 32 tokens)
- smallest top1-top2 logit margin: hf 0.25, ref 0.25
- seconds: prefill 297, per token 63.4 (disk offload, --max-cpu 2GiB)

## sign (198 prompt tokens, grid [1, 20, 36])

- greedy 32 tokens: DIFFER from token 14
- hf : 'This is a simple, stylized illustration of a **road sign** displaying the text **“PS4”**.\n\n### Key elements:\n- **Background**: A'
- ref: 'This is a simple, stylized illustration of a **road sign** set against a solid **light green background**.\n\nThe sign itself is rectangular with a **'
- q8 : 'This is a simple, stylized illustration of a **road sign** set against a solid **light green background**.\n\nThe sign itself is rectangular with a **' (same as hf for the first 14 tokens)
- smallest top1-top2 logit margin: hf 0.00, ref 0.12
- seconds: prefill 252, per token 64.5 (disk offload, --max-cpu 2GiB)

- q8 vs ref: identical for all 32 tokens (q8 also picks 716 at the 15th token, margin 0.25). Run started ~19:45; a second start at 20:24 reused it.

## tall (114 prompt tokens, grid [1, 24, 16])

- greedy 32 tokens: IDENTICAL
- hf : 'This image features a bold, geometric composition centered around a large, solid **orange triangle** with a thin black outline. The triangle is oriented with its base horizontal'
- ref: 'This image features a bold, geometric composition centered around a large, solid **orange triangle** with a thin black outline. The triangle is oriented with its base horizontal'
- q8 : 'This image features a bold, geometric composition centered around a large, solid **orange triangle** with a thin black outline. The triangle is oriented with its base horizontal' (same as hf for the first 32 tokens)
- smallest top1-top2 logit margin: hf 0.00, ref 0.00
- seconds: prefill 182, per token 64.5 (disk offload, --max-cpu 2GiB)

