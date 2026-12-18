// Qwen3 / Qwen3.5 inference on the PS4 GPU (the same command packets as pc/gpu.py).
#ifndef CHAT_ENGINE_H
#define CHAT_ENGINE_H

#include <stdint.h>

#include "conv_disk.h"

// Speculative decoding with the MTP head (engine_spec.inc): the 9B app only. Not the 4B (its own MTP head is not
// converted), nor the 27B mode (GARLIC_27B: Ternary Bonsai 2.5 27B, engine_t27.inc). Without mtp.idx or the q4s model
// it stays off (spec_init fails).
#if !defined(GARLIC_4B)   // (the 27B: its own head and code, engine_spec27.inc; off unless the engine loads it)
#define GARLIC_SPEC 1
#endif
#if defined(GARLIC_VISION) && (defined(GARLIC_4B) || defined(GARLIC_27B))
#error "GARLIC_VISION is for the 9B (Qwen3.5-9B / Ornith-1.5-9B vision tower)"
#endif
#ifdef GARLIC_VISION
#include <stddef.h>
#include "mrope.h"
#define ENGINE_MAX_IMAGES 16       // images in one conversation (KV cache)
#define ENGINE_IMAGE_PAD 248056u   // <|image_pad|>
#define ENGINE_VISION_START 248053u
#define ENGINE_VISION_END 248054u
#endif

typedef struct {
    char name[32];
    uint64_t addr;
    uint32_t rsrc1, rsrc2, user_sgprs, kernarg_sgpr;
} GpuKernel;

#define SWAR_NV 9    // the 1..6-token SWAR variants (engine_swar.inc swar_waves / swar_split)
#define SWAR8_NV 6   // the 8-token SWAR variants (engine_swar.inc swar8_names)
#define SWAR16_NV 2  // the 16-token SWAR variants (engine_swar.inc swar16_names)
#define SWAR_GEMM_NV 7  // the 2D tiled SWAR GEMM variants (engine_swar.inc swar_gemm_names)
#define T27_NV 4     // the 1..3-token 27B fmt 20 decode variants (engine_t27.inc t27_vnames)

typedef struct {
    uint64_t off, size;
    uint32_t rows, cols;
    uint64_t scales;
    uint32_t fmt;
    uint64_t gpu;   // where it lies in GPU memory (in one block or the other: engine_view.inc), 0 if it is not loaded
} Tensor;

typedef void (*ProgressFn)(void* user, float fraction, const char* what);

// Speech to text, one of two models (asr_init), in the GPU memory left after the language model; weights in /data:
// Parakeet TDT 0.6B v3 (assets/asr.idx, asr_vocab.bin) or Nemotron 3.5 ASR (assets/asr_nm.idx, asr_nm_vocab.bin),
// which takes the spoken language as a prompt and uses the same work memory.
enum { ASR_PARAKEET, ASR_NEMOTRON };

#include "asr_lend.h"

typedef struct {
    char name[32];
    uint64_t off, size;
    uint32_t rows, cols;
    uint64_t scales;
} AsrTensor;

typedef struct {
    int ready;
    int kind;                   // ASR_PARAKEET or ASR_NEMOTRON
    int prompt;                 // Nemotron's language prompt (0..127)
    uint32_t n_vocab, blank, n_dur;   // the joint's token outputs (the blank is one of them) and durations after them
    AsrTensor* t;
    uint32_t nt;
    char path[129];
    uint64_t size, model;
    AsrPart part[ASR_PARTS];    // where the weights file's bytes are: one part from `model` on, or the 27B's several
    int n_part;
    float* mel;                 // [128][257] filter bank (CPU copy)
    uint8_t* vocab;             // "PVOC" blob
    uint32_t* piece;            // offset of each token's piece in vocab
    uint32_t n_pieces;
    uint32_t max_frames;        // encoder frames (80 ms each) that fit
    uint64_t mel_in, pe, sub_a, sub_b, x, h, f, qkv, r, att, g2, g, encp;
    uint64_t xh0, xh1, c0, c1, gates, dec, jin, logits, res, dummy;
    uint64_t pbias;             // Nemotron: the prompt projector's bias for the language (2048 floats)
    uint64_t ws_begin, ws_end;  // its GPU work buffers (free for others while it is not transcribing)
    uint64_t flex_len;          // the weights are in flexible (system) memory, this long; 0 if in GPU memory
    volatile int unloaded;      // the weights were released (asr_release); asr_reload brings them back
} Asr;

// Text to speech, first half: Chatterbox Multilingual's T3 (assets/t3.idx; weights in /data): the text tokens of one
// sentence -> speech tokens (25 per second of audio). A Llama of 30 layers, 16 heads of 64, q4i weights.
#define T3_LAYERS 30
#define T3_MAX_SEQ 512   // as MAX_SEQ in shaders/t3.cl: 34 voice rows + text + speech of one sentence

typedef struct {
    int ready;
    AsrTensor* t;
    uint32_t nt;
    char path[129];
    uint64_t size, gpu_size, model;
    int fd;                     // the weights file: embedding rows are read from it
    float inv_freq[32];
    uint64_t rope, kc[T3_LAYERS], vc[T3_LAYERS];
    uint64_t x, xn, qkv, att, part, o, gu, hm, logits, staging;
    const AsrTensor *qkv_w[T3_LAYERS], *o_w[T3_LAYERS], *gu_w[T3_LAYERS], *down_w[T3_LAYERS];
    const AsrTensor *in_n[T3_LAYERS], *post_n[T3_LAYERS], *norm, *head;
    const AsrTensor *text_emb, *text_pos, *speech_emb, *speech_pos, *prefix;
    const GpuKernel *k_qk, *k_attn, *k_comb;
    const GpuKernel *k_rms, *k_mv, *k_att, *k_silu, *k_mvk;   // fused decode step (shaders/t3.cl)
    uint64_t parts;             // partial sums of the split products (o, down): [4][1024]
    const GpuKernel *k_mvb, *k_mvkb, *k_rope, *k_attb;      // batched prefill (several positions per pass)
    uint64_t pf_scratch, pf_size;   // work buffers for the batched prefill (0: one position per pass); t3_scratch
    double s_prefill;           // seconds of the last t3_start's prefill
    int prefill_batched;        // positions per pass in the last prefill
    uint32_t nks;               // K slices for o and down (1 = plain t3_mv; picked by timing at start-up)
    double s_rows, s_sample, s_submit, s_gpu;   // seconds spent per part since the last t3_start (diagnostics)
    const GpuKernel* k_sample;
    uint64_t g_seen, g_res;     // GPU sampling: tokens said so far (bytes), the token drawn
    uint16_t* emb_cache;        // speech_emb rows already read (direct-mapped by token), speech_pos rows 0..511
    int32_t* emb_tag;
    uint16_t* pos_rows;
    int debug;
    // T3's 34 voice rows per language (assets/t3_prefix.bin: native pronunciation, the same speaker row; block 0 =
    // the built-in voice, used for English and any other language), and the one in use
    uint16_t* pre;
    char pre_lang[16][4];
    int npre, pre_sel;
    double last_seconds;        // time of the last t3_generate
    // the sentence in progress (t3_start / t3_next)
    uint8_t seen[6563];
    uint32_t rng;
    int n_in, k, max_out, greedy;
} T3;

// Text to speech, second half: S3Gen (meanflow) + HiFT (assets/s3g.idx, s3g_voice.bin; weights in /data): speech
// tokens -> 24 kHz audio. See engine_s3g.inc.
typedef struct {
    char name[32];
    uint64_t off, size, scales;
    uint32_t rows, cols, fmt, cin, nout;   // fmt: 0 f32, 1 q4i, 2 f16i, 3 f32t; cin: a conv's input channels
} S3Tensor;

typedef struct {               // a voice: prompt speech tokens, prompt mel frames (2 per token), speaker vector
    char lang[4];               // "" = the built-in voice (assets/s3g_voice.bin), else assets/s3g_voice_<lang>.bin
    uint32_t np, nmel;
    int32_t* ptok;
    float* pmel;
    float spk[80];
    float gain;                 // on its audio, so every voice sounds as loud as Garlic's (1 if the file has none)
} S3Voice;

typedef struct {
    int ready, loaded;
    S3Tensor* t;                // sorted by name
    uint32_t nt;
    char path[129];
    uint64_t size;
    S3Voice voice[8];           // [0] the built-in voice, then the languages that have their own (ru, ar, ja)
    int nvoice;
    uint32_t np, nmel;          // the voice in use (s3g_voice): prompt speech tokens, prompt mel frames, speaker vector
    int32_t* ptok;
    float* pmel;
    float spk[80];
    float gain;                 // and the gain for its audio (S3Voice.gain, applied by audio_out.c)
    uint64_t model, scratch, scratch_size;
    const GpuKernel* k[20];
    double s_enc, s_cfm, s_src, s_hift;   // GPU seconds of the last sentence per stage (diagnostics)
    // the sentence in progress
    uint64_t top, phase_base, xin, div, tok, phi, mel, f0, s, S, out, glob_end, t0;
    uint32_t n_tok, T, T2, M, chunk, c0, seed;
    int step;
    double last_seconds;        // time of the last whole sentence
} S3G;

typedef struct {
    // model shape (assets/model.idx)
    uint32_t n_layers, hidden, inter, n_heads, n_kv, head_dim, vocab, max_seq, eos, eos2;
    float eps, rope_theta;
    // Qwen3.5 (model.idx "PMQ5"): Gated DeltaNet shape, partial RoPE, which layers are full attention
    int qwen35, neo, neo_hw;   // (neo.h: neo_hw, the system opened the program in Neo mode; neo, the engine works so)
    uint32_t pf_rows;
    uint32_t n_kh, n_vh, dk, dv, rope_dim, im_start, im_end;
    uint64_t full_mask;     // bit i: layer i is full attention (64 bits: the 27B has 64 layers)
    uint32_t* layer_base;   // index in t[] of each layer's first tensor (attn_norm)
    uint32_t gdn_n;         // tensors per Gated DeltaNet layer: 10; 11 in the 27B (its alpha | beta rows, w_ba, last)
    int has_head;           // untied output head: the last tensor (Qwen3.5-9B), or the one before "ids"
    uint32_t head_idx;      // index of lm_head in t[] (0 = tied to the embedding)
    // The 9B's q4s model (pc/convert_9b_q4s.py): lm_head trimmed to `vocab` rows ordered by frequency; ids[row] is
    // the token id of each row (NULL: rows are ids). The sampled index is a row; engine_run returns the id.
    uint32_t* ids;
    uint32_t last_row;      // the row engine_run drew last (its token: engine_token_of)
    int cpu_embed;          // input embedding rows stay in the file (fmt 4); the CPU reads each token's row
    int fd;                 // the weights file, kept open for those rows
    uint8_t* row_cache;     // direct-mapped cache of embedding rows
    int32_t* row_tag;
    uint32_t row_mask;
    uint64_t staging;       // one dequantized row per step of a submission (GPU memory)
    char weights_path[129];
    uint64_t weights_size;
    uint32_t idx_bytes;     // model.idx: its size and a hash of its bytes (what a conversation kept on the disk names
    uint64_t idx_hash;      // its model by: engine_conv.inc)
    Tensor* t;
    uint32_t n_tensors;

    // GPU-visible memory (Garlic): command buffer, kernel arguments, code, model, caches, activations
    uint8_t* mem;
    uint64_t mem_size, next;
    uint32_t* dcb;
    uint32_t ndw, dcb_cap;
    uint8_t* kargs;
    uint32_t kargs_used, kargs_cap;
    volatile uint32_t* label;
    volatile uint64_t* stamps;
    uint64_t model, rope, layer_cache, attn_part;
#ifdef GARLIC_VISION
    uint64_t rope_mm;
    int mm_on, nmm;
    MmImage mm[ENGINE_MAX_IMAGES];
    int vis_ready;
    char vis_weights_path[256];
    char vis_kernels_path[256];
    char vis_idx_path[256];
    uint32_t vis_depth, vis_hidden, vis_heads, vis_mlp_pad, vis_mlp_true;
    uint32_t vis_patch, vis_temporal, vis_merge, vis_pos_side, vis_out_hidden, vis_in_ch;
    uint32_t vis_n_tensors;
    Tensor* vis_t;
    double vis_last_ms, vis_last_disk_ms;
#endif
    uint64_t *kc, *vc;            // per layer: KV cache (full attention) or conv state / delta-rule state (DeltaNet)
    uint64_t conv_n, state_bytes;
    // Qwen3.5: each full layer's cache is two halves (ATTN_SPLIT in shaders/attn.h); the second halves of all the
    // layers form one block [kv_hi, kv_hi + kv_split) that may be lent out while the context stays under max_seq / 2
    uint64_t kv_hi, kv_split;
    uint32_t ctx_limit;           // positions the conversation may use: max_seq, or max_seq / 2 while kv_hi is lent
    uint32_t lend_ctx;            // ctx_limit while kv_hi is lent (max_seq with the TurboQuant cache)
    // TurboQuant 4-bit KV cache (shaders/attn_tq.h). The whole context fits in a third of the memory, so kv_hi is a
    // block of its own: lending it does not shorten an 8K context.
    int tq;
    uint64_t tq_tab;              // 40 words for the kernels: levels, boundaries, sign bits (pc/turboquant.py)
    const GpuKernel *k_qk_tq, *k_attn_tq, *k_comb_tq;
    const GpuKernel *k_qk_tqr;             // qk_rope_cache_tq_rows (verify.h): all a batch's rows in one dispatch
    // With TurboQuant the context is 16K: positions 0..8191 in the cache block, 8192..16383 at tq_split bytes
    // further, inside kv_hi (so while kv_hi is lent the context is 8K, lend_ctx). With tq32, 32K: four blocks of 8192
    // positions, tq_split bytes apart; kv_hi is the second one and the beginning of the third.
    uint64_t tq_split;
    int tq16;                     // kernels.bin's TurboQuant kernels take tq_split (16K of context)
    int tq32;                     // ...and address 4 blocks (its tq_blocks4 kernel): 32K of context
    int tq64;                     // ...or 8 blocks (tq_blocks8, the 9B's kernels64.bin): 64K of context
    // The Gated DeltaNet state after the system prompt (engine_snap_save / engine_snap_load): a new conversation
    // starts from it instead of reading the prompt again. snap_cap bytes at snap_buf; with 32K they are in the
    // cache's last block, so a conversation that reaches position snap_floor overwrites them (engine_run and the MTP
    // head's verification then drop the copy).
    uint64_t snap_buf, snap_cap;
    int snap_n;                   // positions the saved state stands for (0: none)
    int snap_carry;               // the MTP head's carry is in it
    uint32_t snap_floor;
    // The 27B with 32K: a copy of the whole state after park_n positions (engine_park_save), for the API's prompt
    // cache and the chat's reasoning ("Pensar"). Besides the Gated DeltaNet state it holds the windowed layers' rings,
    // which the positions after park_n overwrite. It is parked at the top of the context cache: the last block (where
    // the system prompt's copy is, so one drops the other) and, when larger than a block, the top of the one before.
    // A write at park_floor or later reaches it, one before park_n changes what it stands for: either drops it.
    uint64_t park_buf;
    uint32_t park_floor;
    int park_n;                   // positions the parked state stands for (0: none)
    int park_carry;               // the MTP head's carry is in it
    // The prompt in batches of up to PF_ROWS tokens (shaders/prefill.h): row buffers for the residual (pf_x),
    // its norm (pf_xn), the projections (pf_a: DeltaNet input, q|k|v|gate or gate|up) and their products (pf_h:
    // attention or delta-rule output, SiLU(gate) * up)
    int pf, pf_off;               // batched prompt available; pf_off = 1: token by token (tests)
    uint64_t pf_x, pf_xn, pf_a, pf_h, pf_wy;
    const GpuKernel *k_mm4r, *k_mm3r, *k_rmsr, *k_silur, *k_sigr, *k_convr, *k_deltar;
    const GpuKernel *k_deltar_split, *k_deltar_split4, *k_deltar_norm;  // optional Neo prefill pair for the model's state format
    const GpuKernel *k_rmsq8, *k_siluq8, *k_sigq8, *k_gnq8;   // norm / SiLU / gate / gnorm straight to int8 (verify.h), when in kernels.bin
    const GpuKernel *k_deltar_wy, *k_deltar_wy_h, *k_deltar_wy_q8;
    double pf_seconds;            // GPU time of the last batched prompt (diagnostics)
    uint64_t submit_tsc;          // when the last submission went to the GPU (submit_go)
    // the fastest product kernel for each matrix shape, timed at start-up (engine.c mm_tune): [0] for batches of
    // more than 16 tokens, [1] for up to 16; r = tokens per group of that kernel
    struct { uint32_t fmt, rows, cols, r[2]; const GpuKernel* k[2]; } pf_mm[8];
    int pf_nmm;
    uint64_t x, xn, attn, hmlp, qkv, lin, o, gu, down, logits, last, history;
    GpuKernel k[320];             // the kernels of kernels.bin
    int nk;
    const GpuKernel *k_embed, *k_rmsnorm, *k_qk, *k_attn, *k_attn_comb, *k_silu, *k_add, *k_mv, *k_sample;
    const GpuKernel *k_sig, *k_conv, *k_delta;   // Qwen3.5 only
    const GpuKernel *k_bsum, *k_mvi, *k_mvi8;    // interleaved Q4 ("q4i", fmt 3) matrices
    const GpuKernel *k_mv3, *k_mv38, *k_copy;    // interleaved Q3 ("q3i", fmt 5); staging row -> x
    uint64_t bsum;                               // block sums of the current matrix-vector input
    // SWAR int4 x int8 products ("q4s", fmt 6; shaders/spec.h): the activations in int8 per block of 32 (x8, dx,
    // init) for up to PF_ROWS rows, the split-K partial sums, and per matrix shape and number of tokens (1..4, and
    // 8: v8, 16: v16) the fastest kernel variant (swar_tune at start-up; engine_swar.inc)
    int swar;
    const GpuKernel *k_qx8, *k_sumsplit, *k_swar[6][SWAR_NV], *k_swar3[6][SWAR_NV];   // q4s (fmt 6), q3s (fmt 8)
    // 8 tokens a read (shaders/swar8.h); NULL: not in kernels.bin, or /data/garlic_lotes.txt = 0
    const GpuKernel *k_swar8[SWAR8_NV], *k_swar38[SWAR8_NV];
    const GpuKernel *k_swar16[SWAR16_NV], *k_swar316[SWAR16_NV];
    const GpuKernel *k_swar_gemm[SWAR_GEMM_NV], *k_swar3_gemm[SWAR_GEMM_NV];
    uint64_t x8, dx8, init8, yp;
    uint64_t yp_rows, yp_floats;                 // split-K partial sums: max rows (1..8 tokens); total floats
    struct { uint32_t rows, cols, fmt; uint8_t v[6], v8, v16, gemm[3]; } swar_tab[24];   // gemm[0..2]: 1+v for 16/32/64
    int swar_n;
    // Ternary Bonsai 2.5 27B (model.idx "PMT5", engine_t27.inc): ternary matrices (fmt 9) on a rotated input, the
    // embedding rows on the disk (fmt 10), lm_head's rare rows on the disk with one probe row per group of them
    int t27;
    uint32_t t27_extra;           // index of the first record after lm_head: signs, margins, rare rows, groups, ids
    uint32_t had_block;           // the rotation's block (1024)
    uint64_t had_signs;           // the sign vectors (GPU), sign_w[i] floats each from sign_off[i]
    uint32_t sign_w[4], sign_off[4];
    int n_signs;
    float *cpu_signs, *emb_tmp;   // the signs of the embedding's width; one row being rotated
    uint64_t xr;                  // the rotated input of a product (pf_rows rows of the widest input)
    uint32_t head_res, n_groups;  // lm_head: rows in GPU memory, then a probe row per group of rows on the disk
    uint64_t probe_margin, probe_out;
    uint32_t rare_rows, *group_first;
    uint8_t* rare_buf;
    float *rare_logit, *res_logit, *xr_cpu;
    int state16;                  // the DeltaNet state in fp16
    int state8;                   // ... or in int8 with a float per 32 values of a row (shaders/q27.cl delta_*_q8)
    const GpuKernel *k_delta_q8, *k_deltar_q8;
    const GpuKernel *k_delta_decode_q8;
    uint32_t kv_kbits, kv_vbits;  // the TurboQuant cache's bits for k and v (4 / 4; the 27B may ask 3 / 3 or 2 / 3)
    const GpuKernel *k_had, *k_mvh, *k_mvb, *k_probe, *k_delta_h, *k_deltar_h, *k_tmm;
    // kernels-27b's products (shaders/tern.h, "tl4" layout: fmt 16 t7, 17 t13, 18 cb6, 19 t13 with 8-bit scales and
    // a float per row after them, 20 t13 with 4-bit scales, each row's largest and the 16 multipliers after them):
    // had_q8 makes the input int8
    // per 128 columns (q8, qdx, qxs), then tmv for 1..3 tokens a dispatch, in split parts added by tern_sum (yp27);
    // the 81 patterns of 4 trits; the sign vectors as bits
    const GpuKernel *k_hq8, *k_tl4[5][3], *k_tsum;
    // t13 with 4-bit scales (fmt 20), kernels-27b's faster variants: _x for 1-3 tokens (8 waves: k_tl4x, 4 waves:
    // k_tl4x4), _pg for 1-3 tokens (n=1: k_tl4pg, n=2,3: k_tl4pg2); NULL (older kernels.bin): fallback
    const GpuKernel *k_tl4x[3], *k_tl4x4[3], *k_tl4pg[2], *k_tl4pg2[2][2];
    // the prompt's batches in fmt 20 (27b-lotes): 6 tokens a dispatch with 16 waves ([0], split 1-2) and 4 with one
    // block a chunk ([1], split 3-6); NULL (an older kernels.bin, or /data/garlic_lotes.txt = 0: tl4m_off): 3 at a time
    const GpuKernel* k_tl4m[2];
    const GpuKernel* k_tl4m8[2];  // Neo: 8 tokens with one or two rows per lane
    int tl4m_off;
    uint32_t tl4_waves, tl4_rpl, sign_bits_off[4];
    uint64_t q8, qdx, qxs, tl4_pat, had_bits, yp27, yp27_bytes;
    // per unique fmt 20 (rows, cols) shape (plus lm_head's 65536 draft rows) and decode n = 1..3: tuned (variant, split)
    struct { uint32_t rows, cols; uint8_t v[3], split[3]; } t27_tab[24];
    int t27_n;
    // float activations instead of int8 in some products (/data/garlic_act.txt; to find what the long context loses):
    // had_f32 rotates the input into xr and tmv_<code>_n<tokens>_<variant>_f[_s8 | _s4] reads it. act_f32: 1 the
    // full-attention layers' wqkv, 2 the Gated DeltaNet layers' w_in, 4 every product; tf32[i]: tensor i takes it
    const GpuKernel *k_hf32, *k_tl4f[5][3];
    uint32_t act_f32;
    uint8_t* tf32;
    // sliding window (model.idx x[14], x[15]): the full-attention layers of win_layers (bit i: layer i) see the last
    // `win` positions only; their cache is a ring of win_ring = win + 64 positions (shaders/attn_long.h *w_* kernels).
    // win_bad: one of them could not run (submit then fails)
    uint32_t win, win_ring, win_bad;
    uint64_t win_layers;
    // lm_head's slot (pc/convert_27b.py --slots): its rows pack_r0 .. pack_r0 + pack_rows hold the chat pack (0) or the
    // code pack (1), read from the weights file by engine_lm_pack; ids_slot: those rows' token ids in each pack
    int packs, pack_cur;
    uint32_t pack_r0, pack_rows;
    uint32_t* ids_slot[2];
    double s_pack;                // seconds the last swap took
    // The file's extension (pc/convert_27b.py --ext, engine_view.inc): the layers its core leaves out (ext_layer, in
    // the whole model's numbering) and lm_head whole (ext_head_rows in use, the ids record's order), records
    // t[n_tensors .. n_tensors + ext_recs). With a second block of GPU memory the engine loads the whole model (whole:
    // t27_view); core keeps the file's own view to go back to. win_fa, win_idx: model.idx's window (x[15], x[14]).
    uint32_t ext_recs, ext_n_layers, ext_layer[4], ext_head_rows, win_fa, win_idx;
    uint64_t ext_off, ext_size;
    int whole;
    struct {
        uint32_t n_layers, head_idx, head_res, n_groups;
        int packs;
        uint64_t full_mask;
        uint32_t* layer_base;
    } core;
    uint32_t* whole_base;         // the whole model's layer_base
    // The MTP head's section of the file (pc/convert_27b.py --mtp, model.idx flag 128): records
    // t[n_tensors + ext_recs .. + mtp_recs); mtp_use: the engine loads it (engine_spec27.inc spec27_setup)
    uint32_t mtp_recs;
    uint64_t mtp_off, mtp_size;
    int mtp_use;
    // the second block (ext_mem.h): only weights go there (engine_place); blk2_next its first free byte
    uint8_t* blk2;
    uint64_t blk2_size, blk2_next;
    // The 9B with a second block (spread): its weights tensor by tensor, those that fill the second block best there
    // (engine_view.inc spread_pick; spread_n of them), the rest in the engine's block; what that frees there goes to
    // the context (64K with kernels64.bin), the resident embedding rows and the API's second saved state
    // (pc/budget_9b.py). Without the block the weights are one piece, as ever.
    int spread;
    uint32_t spread_n;
    // Resident embedding rows (spread): a table of q4row rows in the engine's block. Slots 0 .. row_nd - 1 are the MTP
    // head's draft rows (lm_head's first rows; read from the head's file by spec_load, row_nd_ok), the next row_nx
    // the rows of the tokens assets/rows_extra.bin lists (read from the embedding at start-up). row_slot[token]: its
    // slot, 0xFFFF none. fetch_row and the head take a row from here instead of the disk.
    uint64_t rowtab;
    uint32_t row_nd, row_nx;
    int row_nd_ok;
    uint16_t* row_slot;
    uint32_t* row_extra;          // rows_extra.bin's token ids (ascending)
    uint64_t read_more;           // bytes read after the weights at start-up (the loading bar counts them)
    // The API's system prefix: Gated DeltaNet state after pin_n positions, and the windowed rings on the 27B.
    // In a dedicated buffer (9B with spread, or 27B in Neo mode), separate from the per-turn park.
    uint64_t pin_buf, pin_cap;
    int pin_n, pin_carry;
    // The 27B's dictation on demand (engine_asr27.inc): memory of the engine's block lent to the dictation while the
    // user dictates. kv_all: the context cache's first block (tq_split bytes each); kv_high: where the last write into
    // the cache ended (engine_kv_touch): no position from there on holds anything the model will read.
    uint64_t kv_all;
    int kv_high;
    volatile int a27_state;       // 0: the model is whole; 1: lent; 2: being put back; 3: could not be put back
    volatile int a27_cancel;      // asr27_load gives up between two reads
    uint32_t a27_lent[16];        // the matrices lent (indices in t[]), read again from the file by asr27_return
    int a27_n;
    int a27_head;                 // the MTP head's memory is lent too; after that: the head is not on again yet
    int a27_nk;                   // the kernels there were before the dictation's (0: none added)
    // rope_free: the 27B with the windowed kernels: every full-attention layer's cache is written by them, RoPE from
    // 32 frequencies (attn_long_rope) instead of the [max_seq][rope_dim] table (4 MiB at 16K): engine_t27.inc t27_attn
    int rope_free;
    double s_rare;                // seconds spent on lm_head's rows from the disk (diagnostics)
    uint32_t n_rare_checks, n_rare_rows_read, n_rare_hits;
    uint32_t init_state[256];
    uint64_t tsc_freq;
    double last_gpu_seconds;
    char error[160];
    Asr asr;
    T3 t3;
    S3G s3;
} Engine;

// Direct memory engine_init leaves to the system (MiB; main.c sets it before engine_init).
extern int eng_margin_mb;
// 1: on a PS4 Pro in Neo mode the engine works as on a base PS4 (Settings' Pro mode off; main.c sets it before
// engine_init). Its memory stays the Neo mode's (neo.h).
extern int eng_neo_off;
extern int eng_lean;   // the lean build's kernel arguments (2 MiB, 16 tokens a submission); 0: as the normal build
// A second block of direct memory the GPU can use (ext_mem.h; main.c asks for it at start-up): its address and size,
// NULL and 0 without one. (The engine does not lay anything out in it yet.)
extern void* eng_ext_addr;
extern uint64_t eng_ext_size;
// Called by engine_init, if set, when the GPU self-test has ended well, before the weights are read (main.c: the
// second block's one-try marker, ext_try.inc).
extern void (*eng_selftest_done)(void);
// GPU memory engine_init keeps free for what loads after it (MiB: the voice's T3 and the dictation's work memory,
// main.c): the 32K context is only laid out if it leaves that much, else the context is 16K.
extern int eng_tail_mb;
// Positions of context engine_init lays out at most (main.c: 0 = as many as the kernels and the memory allow;
// /data/garlic_ctx.txt, a test aid, can say 16384)
extern int eng_ctx_max;
// The model chosen from the models folder (main.c, models.h), set before engine_init: the weights file model.idx
// names is read from eng_model_dir instead of the package or /data, and the MTP head's (spec_init) from eng_mtp_dir.
// NULL = the usual places.
extern const char* eng_model_dir;
extern const char* eng_mtp_dir;
// Reads model.idx and kernels.bin from assets_dir, reserves GPU memory and loads the weights file.
int engine_init(Engine* e, const char* assets_dir, ProgressFn progress, void* user);
// Before engine_init: whether assets_dir's model.idx (a 27B one) describes an extension of the weights file and the
// file has it. Without it the engine does not use a second block of direct memory (engine_view.inc), so the app must
// not count on that block either.
int engine_ext_ready(const char* assets_dir);
// Runs n tokens through the model starting at position pos0 and samples the token after the last one.
// temperature 0 = greedy. Returns 0 and the sampled token in *next, or -1 with e->error set.
// (n >= 4 goes through the layers in batches of up to 32 tokens, shaders/prefill.h, unless e->pf_off.)
int engine_run(Engine* e, const uint32_t* tokens, int n, int pos0, float temperature, uint32_t seed, uint32_t* next);
// engine_run with flags (ENGINE_RUN_CONT), or with next = NULL: a piece of a prompt more pieces follow, so the
// token after its last one is not drawn -- the final norm, lm_head, sample, probe_check, t27_rare and the MTP
// head's prefill are left for the piece that ends the prompt.
#define ENGINE_RUN_CONT 1   // the piece continues one that ended at pos0: no small first batch (PF_FIRST)
int engine_run_ex(Engine* e, const uint32_t* tokens, int n, int pos0, float temperature, uint32_t seed,
                  uint32_t* next, int flags);
#ifdef GARLIC_VISION
int engine_image(Engine* e, int slot0, int lh, int lw, const float* rows);
int engine_vision_init(Engine* e, const char* assets_dir);
int engine_vision_ready(const Engine* e);
int engine_vision_encode(Engine* e, const uint8_t* img_bytes, size_t img_len, int max_pixels,
                         float** out_rows, int* out_lh, int* out_lw);
#endif
// Test aid: one pass of n rows as the prompt's batches run it (the last row's logits, temperature 0)
int engine_rows_pass(Engine* e, const uint32_t* tokens, int n, int pos0, uint32_t* next);
// The token id of an lm_head row (rows are ids unless lm_head is trimmed: Engine.ids), and the row of a token id
// (-1 if that token is not in lm_head: it can be read but not written).
uint32_t engine_token_of(const Engine* e, uint32_t row);
// The 27B with a slot in lm_head: the code pack (1) or the chat pack (0) in it, between two engine_run calls. 0 when
// done or nothing to do (no slot, already that pack), -1 on error.
int engine_lm_pack(Engine* e, int code);
int32_t engine_row_of(const Engine* e, uint32_t token);
// Forget the conversation: clears the Gated DeltaNet states (the KV cache is simply overwritten from position 0).
void engine_reset(Engine* e);
// The Gated DeltaNet states saved to GPU memory at buf (engine_state_size bytes; save 1) or put back from it
// (save 0), so that the conversation can go back to the position where they were saved. 0 = done.
uint64_t engine_state_size(const Engine* e);
int engine_state_copy(Engine* e, uint64_t buf, int save);
// The state after the first n positions (the system prompt) kept in snap_buf, and put back (0 = done; -1: no room,
// none saved, or overwritten since). engine_snap_drop forgets it.
int engine_snap_save(Engine* e, int n);
int engine_snap_load(Engine* e);
void engine_snap_drop(Engine* e);
// The API system prefix in a buffer of its own (pin_buf 0: none), including windowed rings on 27B: after the first n
// positions, kept until a position before n is written. 0 = done; -1: no buffer, none saved, or dropped since.
int engine_pin_save(Engine* e, int n);
int engine_pin_load(Engine* e);
void engine_pin_drop(Engine* e);
// The whole state after the first n positions parked (park_*; the 27B with 32K only), and put back (0 = done; -1: no
// place for it, n past its floor, none parked, or overwritten since). engine_park_room says whether a park after n
// positions can be made, and where its floor is (*reach, if not NULL; 0: no place). engine_park_bytes: its size.
int engine_park_room(const Engine* e, int n, uint32_t* reach);
uint64_t engine_park_bytes(const Engine* e);
int engine_park_save(Engine* e, int n);
int engine_park_load(Engine* e);
// Reserve the park for a disk read, then restore the packed state after the read succeeds.
uint64_t engine_park_buf(Engine* e, int n);
int engine_park_restore(Engine* e, int n);
// Positions [pos0, pos0 + n) of the cache are about to be written (engine_run, the MTP head's verification): drops
// the saved and the parked states if they overwrite them, and S3Gen's weights kept in kv_hi if they reach it
void engine_kv_touch(Engine* e, int pos0, int n);
// The conversation on the disk (conv_disk.h, engine_conv.inc). engine_conv_pos_bytes: the attention cache's bytes per
// position, 0 when this cache is not one that is kept (then nothing else here is called). engine_conv_runs: the
// cache's memory for positions [pos0, pos0 + n), as a ConvRunsFn (engine: the Engine). engine_conv_sig: what names
// the model, the cache and the app. engine_conv_loaded: positions [0, n) were just read from the disk into the cache
// (the states the engine keeps there are dropped as for any write, and the MTP head follows from position n).
uint32_t engine_conv_pos_bytes(const Engine* e);
int engine_conv_runs(void* engine, uint32_t pos0, uint32_t n, ConvRunFn run, void* io);
void engine_conv_sig(const Engine* e, const char* app, ConvSig* sig);
void engine_conv_loaded(Engine* e, int n);
// Load the dictation model (ASR_PARAKEET or ASR_NEMOTRON; prompt: Nemotron's language) into the GPU memory still
// free (after engine_init). 0 if ready, -1 if missing or too big (nothing is kept then: the other one can be tried).
int asr_init(Engine* e, const char* assets_dir, int model, int prompt);
int engine_flex_test(Engine* e);
// Load T3 into the GPU memory still free. 0 if ready.
int t3_init(Engine* e, const char* assets_dir);
// Speech tokens for one sentence (text tokens with start 255 and stop 0): sampled as the official code
// (repetition penalty 1.2, temperature 0.8, min_p 0.05), or greedy for tests. Returns how many, -1 on error.
int t3_generate(Engine* e, const uint16_t* text, int n_text, uint16_t* out, int max_out, uint32_t seed, int greedy);
// The same one token at a time: t3_start runs the prefill, then each t3_next gives the next speech token (-1 when
// the sentence is finished, -2 on error).
int t3_start(Engine* e, const uint16_t* text, int n_text, int max_out, uint32_t seed, int greedy);
int t3_next(Engine* e);
// The voice rows for a language ("es", "pt", ...): its native ones if there are, else the built-in voice's.
void t3_voice(Engine* e, const char* lang);
// Work memory for the batched prefill (up to T3_PF positions per pass, the same results bit for bit as one at a
// time): Parakeet's work buffers in voice mode, which are idle while T3 runs. 0 = one position per pass.
void t3_scratch(Engine* e, uint64_t base, uint64_t size);
// S3Gen: index, voice and kernels (no GPU memory). s3g_load reads the weights into `weights` and takes `scratch`
// as its work memory. Then per sentence: s3g_begin (returns how many tokens it takes, -1 on error) and s3g_step
// until it returns -1: each call runs one part on the GPU and returns how many new samples it put in out (0 for
// the parts before the vocoder), -2 on error.
int s3g_init(Engine* e, const char* assets_dir);
// S3Gen's voice for a language ("ru", ...): its own if assets has one, else the built-in voice. Takes effect at the
// next s3g_begin.
void s3g_voice(Engine* e, const char* lang);
int s3g_load(Engine* e, uint64_t weights, uint64_t wsize, uint64_t scratch, uint64_t ssize);
int s3g_begin(Engine* e, const uint16_t* tokens, int n, uint32_t seed);
int s3g_step(Engine* e, float* out, int max);
// Lend the second half of the language model's context (kv_hi, kv_split bytes): from then on ctx_limit is
// lend_ctx (max_seq / 2; with the TurboQuant cache and 8K of context, kv_hi is spare memory and the context stays
// max_seq), so positions past it must not be in use. engine_kv_return gives it back (contents are not kept).
uint64_t engine_kv_lend(Engine* e, uint64_t* size);
void engine_kv_return(Engine* e);
// 16 kHz mono audio -> UTF-8 text. Returns 0, or -1 with e->error set.
int asr_transcribe(Engine* e, const float* audio, int n, char* text, int max);
// With the 9B, the dictation weights (Parakeet's or Nemotron's, 338 MiB) live in system memory, which leaves ~20 MiB
// for everything else. asr_release gives them back while Python runs (it needs a heap of up to 64 MiB); asr_reload
// maps and reads them again (~4 s, safe to call from another thread; 0 when ready). Both do nothing if the weights are in GPU memory.
void asr_release(Engine* e);
// While released (the 9B): the weights' memory, still mapped, for Python's heap and stack (NULL and 0 otherwise).
void* asr_lent(Engine* e, uint64_t* size);
int asr_reload(Engine* e);
// The 27B's dictation on demand (the whole model with its second block only). asr27_load: the dictation model (as
// asr_init's) loaded into memory the model lends; the model does not run until asr27_return has read back what was
// lent (engine_run waits for a return under way and fails while the memory is lent). Both may run in a thread of
// their own while the model is idle. 0, or -1 with e->error: after a failed asr27_load the model is whole again.
// asr27_busy: 1 while lent, 2 while being put back, 3 if it could not be put back, 0 when the model is whole.
int asr27_load(Engine* e, const char* assets_dir, int model, int prompt);
int asr27_return(Engine* e);
int asr27_busy(const Engine* e);

// Speculative decoding with Qwen3.5's MTP head (GARLIC_SPEC; engine_spec.inc). spec_init reads mtp.idx from the
// engine's assets; spec_load puts the head, its draft rows and its cache into [base, base + size) (T3's weights
// memory, outside voice mode); start = the conversation position it follows from (0 = empty; after voice mode,
// where the conversation is).
int spec_init(Engine* e, const char* dir);
int spec_load(Engine* e, uint64_t base, uint64_t size, int start);
void spec_unload(Engine* e);
int spec_active(const Engine* e);
// The head follows the conversation from pos on, without what its cache holds of the positions before (engine.c)
void spec_follow(Engine* e, int pos);
// One cycle: feeds tok (drawn last, at pos) and the draft's tokens, keeps what the exact acceptance keeps (out[0..*n_out),
// at most max_new - 1 of them) and draws the next token. Same distribution as engine_run one token at a time.
int engine_spec_step(Engine* e, uint32_t tok, int pos, float temperature, uint32_t seed, int max_new, uint32_t* out,
                     int* n_out, uint32_t* next);
void spec_stats(const Engine* e, char* buf, int n);
void spec_stats_reset(void);
// T3's weights read again into their memory (after the head borrowed it).
int t3_reload(Engine* e);
// The draft length cap (0 = the head off; k < 0 keeps it); returns the old one.
int spec_kmax(int k);
float spec_theta(float theta);   // the draft's stop threshold (theta < 0 keeps it); returns the old one

#endif
