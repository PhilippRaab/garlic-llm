// The 9B's kernel set: everything chat.cl has, plus the SWAR products and the speculative decoding with the MTP
// head (spec.h), the faster verification's kernels (verify.h), and the prompt's products with 8 tokens a read of
// the weights (swar8.h and swar_gemm.h).

#include "chat.cl"
#include "spec.h"
#include "verify.h"
#include "swar8.h"
#include "swar_gemm.h"
