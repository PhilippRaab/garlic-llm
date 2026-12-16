# PS4 Pro decode limits

## 9B: three speculative drafts

Keep `SPEC_KMAX = 3` in `chat/engine_spec.inc`, including in Neo mode. The
default verification path uses `rows_pmax`, `rows_cand` and `spec_accept_c`
from the bundled 9B kernels. Their candidate workspace
(`shaders/verify.h`, `CB_SLOTS = 8`) indexes the `K + 1` target logits rows
followed by the `K` draft logits rows. Four drafts would need nine slots.
Slot 8 is outside the layout: the top/count writes would overlap other
workspace fields and candidate writes can run past the allocation. Increasing
only the host allocation would not fix the compiled offsets.

The existing SWAR strip path can split five or six rows into a four-row chunk
and a tail, but that does not change the candidate layout. The host allocations
for `Q`, `L`, `raw` and `xs` would also grow with the cap; `E` and `Hc`
are already sized for prompt batches. A higher cap would need a revised
candidate layout and rebuilt kernels or a separately validated slower sampling
path, plus verification of the row-dependent attention, convolution and
DeltaNet kernels and the memory budget. Leave the existing `theta` early stop
and 9B memory budget unchanged.
