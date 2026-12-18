// Streamed PS4 GPU vision encoder for Qwen3.5-9B / Ornith-1.5-9B (M5).
// Included by chat/engine.c when GARLIC_VISION is defined.
//
// Memory design (PS4 Pro Neo safe — 0 MiB permanent GPU allocation!):
//   - At engine_vision_init(): parses vis.idx (12 KiB CPU RAM) and verifies kernels_vision.bin +
//     qwen3.5-9b-vis.bin on disk. Leaves 64K KV cache, MTP head, pin_buf, rowtab, and text turns untouched.
//   - At engine_vision_encode(): borrows ~55 MiB (single-buffered) or ~78 MiB (double-buffered, overlapping
//     SSD pread of block i+1 with GPU execution of block i) from the free GPU tail [e->next, e->mem_size),
//     runs the 27-block ViT + 2x2 merger on the GPU, copies the [lh*lw, 4096] float32 visual tokens to a
//     caller-owned malloc buffer, and restores e->next.

#include <sys/stat.h>

#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "vis_pre.h"

#define VIS_HEAD_RECS 3
#define VIS_BLOCK_RECS 12
#define VIS_MERGER_RECS 6
#define VIS_LN_EPS 1e-6f
#define VIS_ROPE_THETA 10000.0f

typedef struct {
    GpuKernel gemm_f16;
    GpuKernel pos_add;
    GpuKernel layernorm;
    GpuKernel gemm_q8i;
    GpuKernel rope_qkv;
    GpuKernel attn;
} VisKernels;

static double vis_now_s(const Engine* e) {
    return e->tsc_freq ? (double)sceKernelReadTsc() / (double)e->tsc_freq : 0.0;
}

static int vis_pread_all(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int vis_file_ok(const char* path, uint64_t expected_size) {
    if (!path || !path[0]) return 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    off_t sz = lseek(fd, 0, SEEK_END);
    close(fd);
    if (sz < 0) return 0;
    return expected_size == 0 || (uint64_t)sz == expected_size;
}

static int vis_load_kernels_at(Engine* e, const char* path, VisKernels* vk) {
    size_t sz = 0;
    uint8_t* d = (uint8_t*)read_file(path, &sz);
    if (!d || sz < 12 || memcmp(d, "PKRN", 4) != 0) {
        free(d);
        fail(e, "vision: cannot read %s", path);
        return -1;
    }
    uint32_t n = 0, text_sz = 0;
    memcpy(&n, d + 4, 4);
    memcpy(&text_sz, d + 8, 4);
    if (12ull + (uint64_t)n * 52 + text_sz > sz) {
        free(d);
        fail(e, "vision: truncated %s", path);
        return -1;
    }
    uint64_t text = gpu_alloc(e, text_sz);
    if (!text) {
        free(d);
        fail(e, "vision: out of GPU memory for kernels (%u B)", text_sz);
        return -1;
    }
    memcpy((void*)(uintptr_t)text, d + 12 + (size_t)n * 52, text_sz);
    memset(vk, 0, sizeof(*vk));
    int found = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t* r = d + 12 + (size_t)i * 52;
        GpuKernel k;
        memset(&k, 0, sizeof(k));
        memcpy(k.name, r, 32);
        k.name[31] = 0;
        uint32_t entry = 0;
        memcpy(&entry, r + 32, 4);
        memcpy(&k.rsrc1, r + 36, 4);
        memcpy(&k.rsrc2, r + 40, 4);
        memcpy(&k.user_sgprs, r + 44, 4);
        memcpy(&k.kernarg_sgpr, r + 48, 4);
        k.addr = text + entry;
        if (!strcmp(k.name, "vis_gemm_f16")) { vk->gemm_f16 = k; found |= 1; }
        else if (!strcmp(k.name, "vis_pos_add")) { vk->pos_add = k; found |= 2; }
        else if (!strcmp(k.name, "vis_layernorm")) { vk->layernorm = k; found |= 4; }
        else if (!strcmp(k.name, "vis_gemm_q8i")) { vk->gemm_q8i = k; found |= 8; }
        else if (!strcmp(k.name, "vis_rope_qkv")) { vk->rope_qkv = k; found |= 16; }
        else if (!strcmp(k.name, "vis_attn")) { vk->attn = k; found |= 32; }
    }
    free(d);
    if (found != 63) {
        fail(e, "vision: missing kernels in %s (mask 0x%x)", path, found);
        return -1;
    }
    return 0;
}

int engine_vision_init(Engine* e, const char* assets_dir) {
    e->vis_ready = 0;
    free(e->vis_t);
    e->vis_t = NULL;
    e->vis_n_tensors = 0;
    if (!e->qwen35 || !e->cpu_embed || !e->rope_mm) return -1;

    snprintf(e->vis_idx_path, sizeof(e->vis_idx_path), "%s/vis.idx", assets_dir);
    snprintf(e->vis_kernels_path, sizeof(e->vis_kernels_path), "%s/kernels_vision.bin", assets_dir);

    size_t sz = 0;
    uint8_t* d = (uint8_t*)read_file(e->vis_idx_path, &sz);
    if (!d || sz < 196 || memcmp(d, "PMVS", 4) != 0) {
        free(d);
        return -1;
    }
    uint32_t ver = 0, nrec = 0;
    uint64_t fsize = 0;
    memcpy(&ver, d + 4, 4);
    if (ver != 1) {
        free(d);
        return -1;
    }
    char idx_path[129];
    memcpy(idx_path, d + 8, 128);
    idx_path[128] = 0;
    memcpy(&fsize, d + 136, 8);
    memcpy(&nrec, d + 144, 4);
    uint32_t cfg[12];
    memcpy(cfg, d + 148, 48);
    if (196ull + (uint64_t)nrec * 36 > sz) {
        free(d);
        return -1;
    }
    uint32_t expected_recs = VIS_HEAD_RECS + cfg[0] * VIS_BLOCK_RECS + VIS_MERGER_RECS;
    if (nrec != expected_recs || cfg[1] % 64 != 0 || cfg[3] % 64 != 0 || cfg[9] != e->hidden) {
        free(d);
        return -1;
    }
    Tensor* t = (Tensor*)calloc(nrec, sizeof(Tensor));
    if (!t) {
        free(d);
        return -1;
    }
    const uint8_t* p = d + 196;
    for (uint32_t i = 0; i < nrec; i++, p += 36) {
        memcpy(&t[i].off, p + 0, 8);
        memcpy(&t[i].size, p + 8, 8);
        memcpy(&t[i].rows, p + 16, 4);
        memcpy(&t[i].cols, p + 20, 4);
        memcpy(&t[i].scales, p + 24, 8);
        memcpy(&t[i].fmt, p + 32, 4);
    }
    free(d);

    // Check kernels_vision.bin exists
    if (!vis_file_ok(e->vis_kernels_path, 0)) {
        free(t);
        return -1;
    }

    // Locate qwen3.5-9b-vis.bin:
    //   1) /data/ornith_dual_models/qwen3.5-9b-vis.bin (Ornith dual layout)
    //   2) path embedded in vis.idx (/data/qwen3.5-9b-vis.bin)
    //   3) <assets_dir>/qwen3.5-9b-vis.bin
    char cand[3][256];
    snprintf(cand[0], sizeof(cand[0]), "/data/ornith_dual_models/qwen3.5-9b-vis.bin");
    snprintf(cand[1], sizeof(cand[1]), "%s", idx_path);
    snprintf(cand[2], sizeof(cand[2]), "%s/qwen3.5-9b-vis.bin", assets_dir);
    e->vis_weights_path[0] = 0;
    for (int i = 0; i < 3; i++) {
        if (vis_file_ok(cand[i], fsize)) {
            snprintf(e->vis_weights_path, sizeof(e->vis_weights_path), "%s", cand[i]);
            break;
        }
    }
    if (!e->vis_weights_path[0]) {
        free(t);
        say("vision: weights not found (expected %s or %s, %llu B)", cand[0], cand[1],
            (unsigned long long)fsize);
        return -1;
    }

    e->vis_depth = cfg[0];
    e->vis_hidden = cfg[1];
    e->vis_heads = cfg[2];
    e->vis_mlp_pad = cfg[3];
    e->vis_mlp_true = cfg[4];
    e->vis_patch = cfg[5];
    e->vis_temporal = cfg[6];
    e->vis_merge = cfg[7];
    e->vis_pos_side = cfg[8];
    e->vis_out_hidden = cfg[9];
    e->vis_in_ch = cfg[10];
    e->vis_n_tensors = nrec;
    e->vis_t = t;
    e->vis_ready = 1;
    say("vision: ready (%u blocks, streamed from %s, 0 MiB permanent GPU RAM)", e->vis_depth, e->vis_weights_path);
    return 0;
}

int engine_vision_ready(const Engine* e) { return e && e->vis_ready; }

// Read contiguous range of records [first .. last] from fd into GPU staging slot `dst`.
static int vis_read_span(int fd, const Tensor* t, uint32_t first, uint32_t last, uint64_t dst, uint64_t* base_off) {
    uint64_t off0 = t[first].off;
    uint64_t end = t[last].off + t[last].size;
    *base_off = off0;
    return vis_pread_all(fd, (void*)(uintptr_t)dst, (size_t)(end - off0), off0);
}

static inline uint64_t vis_ptr(uint64_t slot, uint64_t base_off, const Tensor* r) {
    return slot + (r->off - base_off);
}

static void vis_dispatch_block(Engine* e, const VisKernels* vk, uint64_t slot, uint64_t base_off, const Tensor* b,
                               uint64_t x, uint64_t h, uint64_t buf, uint64_t cos_g, uint64_t sin_g, uint32_t N) {
    uint32_t D = e->vis_hidden, H = e->vis_heads, HD = D / H, MLP = e->vis_mlp_pad;
    uint32_t nb8 = (N + 7) / 8;

    // 1. h = LN1(x)
    dispatch(e, &vk->layernorm,
             args(e, "ppppuf", x, vis_ptr(slot, base_off, &b[0]), vis_ptr(slot, base_off, &b[1]), h, D,
                  (double)VIS_LN_EPS),
             N, 256);

    // 2. buf (qkv) = h @ qkv_w^T + qkv_b  [N, 3*D]
    uint64_t qkv_w = vis_ptr(slot, base_off, &b[2]);
    dispatch(e, &vk->gemm_q8i,
             args(e, "ppppppuuuuu", h, qkv_w, qkv_w + b[2].scales, vis_ptr(slot, base_off, &b[3]), x, buf, N, 3 * D, D,
                  0u, 0u),
             (3 * D / 64) * nb8, 64);

    // 3. in-place 2D RoPE on Q and K in buf
    dispatch(e, &vk->rope_qkv, args(e, "pppuu", buf, cos_g, sin_g, H, HD), N * H, 64);

    // 4. h = non-causal self-attention(buf)  [N, D]
    dispatch(e, &vk->attn, args(e, "ppuuuf", buf, h, N, H, HD, 1.0 / sqrt((double)HD)), N * H, 64);

    // 5. x = x + h @ proj_w^T + proj_b  [N, D]
    uint64_t proj_w = vis_ptr(slot, base_off, &b[4]);
    dispatch(e, &vk->gemm_q8i,
             args(e, "ppppppuuuuu", h, proj_w, proj_w + b[4].scales, vis_ptr(slot, base_off, &b[5]), x, x, N, D, D, 0u,
                  1u),
             (D / 64) * nb8, 64);

    // 6. h = LN2(x)
    dispatch(e, &vk->layernorm,
             args(e, "ppppuf", x, vis_ptr(slot, base_off, &b[6]), vis_ptr(slot, base_off, &b[7]), h, D,
                  (double)VIS_LN_EPS),
             N, 256);

    // 7. buf = gelu_tanh(h @ fc1_w^T + fc1_b)  [N, MLP]
    uint64_t fc1_w = vis_ptr(slot, base_off, &b[8]);
    dispatch(e, &vk->gemm_q8i,
             args(e, "ppppppuuuuu", h, fc1_w, fc1_w + b[8].scales, vis_ptr(slot, base_off, &b[9]), x, buf, N, MLP, D,
                  1u, 0u),
             (MLP / 64) * nb8, 64);

    // 8. x = x + buf @ fc2_w^T + fc2_b  [N, D]
    uint64_t fc2_w = vis_ptr(slot, base_off, &b[10]);
    dispatch(e, &vk->gemm_q8i,
             args(e, "ppppppuuuuu", buf, fc2_w, fc2_w + b[10].scales, vis_ptr(slot, base_off, &b[11]), x, x, N, D, MLP,
                  0u, 1u),
             (D / 64) * nb8, 64);
}

int engine_vision_encode(Engine* e, const uint8_t* img_bytes, size_t img_len, int max_pixels, float** out_rows,
                         int* out_lh, int* out_lw) {
    *out_rows = NULL;
    *out_lh = *out_lw = 0;
    if (!e->vis_ready) {
        fail(e, "vision encoder not initialized");
        return -1;
    }
    if (max_pixels <= 0) max_pixels = VIS_CAP_PIXELS;
    if (max_pixels > VIS_MAX_PATCHES * (int)(e->vis_patch * e->vis_patch))
        max_pixels = VIS_MAX_PATCHES * (int)(e->vis_patch * e->vis_patch);

    double t_start = vis_now_s(e), disk_s = 0.0;

    // 1. Decode compressed image (JPEG/PNG/GIF/BMP) -> uint8 RGB
    int src_w = 0, src_h = 0, src_ch = 0;
    uint8_t* rgb = stbi_load_from_memory(img_bytes, (int)img_len, &src_w, &src_h, &src_ch, 3);
    if (!rgb) {
        fail(e, "vision: image decode failed (%s)", stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return -1;
    }
    int factor = (int)(e->vis_patch * e->vis_merge);
    int dst_h = 0, dst_w = 0;
    if (vis_smart_resize(src_h, src_w, factor, VIS_MIN_PIXELS, max_pixels, &dst_h, &dst_w)) {
        stbi_image_free(rgb);
        fail(e, "vision: bad image aspect ratio (%dx%d)", src_w, src_h);
        return -1;
    }
    uint32_t gh = (uint32_t)(dst_h / (int)e->vis_patch);
    uint32_t gw = (uint32_t)(dst_w / (int)e->vis_patch);
    uint32_t N = gh * gw;
    uint32_t merge = e->vis_merge;
    uint32_t lh = gh / merge, lw = gw / merge, n_tok = lh * lw;
    if (N == 0 || N > VIS_MAX_PATCHES) {
        stbi_image_free(rgb);
        fail(e, "vision: grid %ux%u (%u patches) exceeds max %d", gh, gw, N, VIS_MAX_PATCHES);
        return -1;
    }

    uint8_t* resized = (uint8_t*)malloc((size_t)dst_h * dst_w * 3);
    if (!resized || vis_resize_bicubic_rgb(rgb, src_h, src_w, resized, dst_h, dst_w)) {
        free(resized);
        stbi_image_free(rgb);
        fail(e, "vision: resize failed");
        return -1;
    }
    stbi_image_free(rgb);

    // 2. Borrow temporary arena from free GPU tail [e->next, e->mem_size)
    uint64_t saved_next = e->next;
    int fd = -1;
    int rc = -1;

    VisKernels vk;
    if (vis_load_kernels_at(e, e->vis_kernels_path, &vk)) goto done;

    uint32_t D = e->vis_hidden;
    uint32_t HD = D / e->vis_heads;
    uint32_t in_dim = e->vis_in_ch * e->vis_temporal * e->vis_patch * e->vis_patch;
    uint32_t buf_cols = e->vis_mlp_pad > D * merge * merge ? e->vis_mlp_pad : D * merge * merge;
    if (3 * D > buf_cols) buf_cols = 3 * D;

    // Max single-stage weight span: head, any block, merger(norm+fc1), merger(fc2)
    const Tensor* vt = e->vis_t;
    uint64_t max_span = vt[2].off + vt[2].size - vt[0].off;
    for (uint32_t i = 0; i < e->vis_depth; i++) {
        uint32_t b0 = VIS_HEAD_RECS + i * VIS_BLOCK_RECS;
        uint64_t sp = vt[b0 + VIS_BLOCK_RECS - 1].off + vt[b0 + VIS_BLOCK_RECS - 1].size - vt[b0].off;
        if (sp > max_span) max_span = sp;
    }
    uint32_t m0 = VIS_HEAD_RECS + e->vis_depth * VIS_BLOCK_RECS;
    uint64_t m_sp1 = vt[m0 + 3].off + vt[m0 + 3].size - vt[m0].off;         // norm + fc1 + biases
    uint64_t m_sp2 = vt[m0 + 5].off + vt[m0 + 5].size - vt[m0 + 4].off;     // fc2 + bias
    if (m_sp1 > max_span) max_span = m_sp1;
    if (m_sp2 > max_span) max_span = m_sp2;
    max_span = (max_span + 4095ull) & ~4095ull;

    uint64_t g_x = gpu_alloc(e, (uint64_t)N * D * 4);
    uint64_t g_h = gpu_alloc(e, (uint64_t)N * D * 4);
    uint64_t g_buf = gpu_alloc(e, (uint64_t)N * buf_cols * 4);
    uint64_t g_idx4 = gpu_alloc(e, (uint64_t)N * 4 * 4);
    uint64_t g_w4 = gpu_alloc(e, (uint64_t)N * 4 * 4);
    uint64_t g_cos = gpu_alloc(e, (uint64_t)N * (HD / 2) * 4);
    uint64_t g_sin = gpu_alloc(e, (uint64_t)N * (HD / 2) * 4);
    uint64_t wslot[2] = {0, 0};
    wslot[0] = gpu_alloc(e, max_span);
    int dbl = (e->mem_size - e->next >= max_span + 4096ull);
    if (dbl) wslot[1] = gpu_alloc(e, max_span);

    if (!g_x || !g_h || !g_buf || !g_idx4 || !g_w4 || !g_cos || !g_sin || !wslot[0]) {
        fail(e, "vision: need %.1f MiB free GPU tail (have %.1f MiB)",
             (double)(N * (2ull * D + buf_cols) * 4 + max_span) / 1048576.0,
             (double)(e->mem_size - saved_next) / 1048576.0);
        goto done;
    }

    // 3. Patchify directly into g_buf, fill pos weights and 2D RoPE tables directly into GPU memory
    vis_patchify_rgb(resized, dst_h, dst_w, (int)e->vis_patch, (int)merge, (int)e->vis_temporal,
                     (float*)(uintptr_t)g_buf);
    free(resized);
    resized = NULL;
    vis_pos_weights((int)gh, (int)gw, (int)merge, (int)e->vis_pos_side, (uint32_t*)(uintptr_t)g_idx4,
                    (float*)(uintptr_t)g_w4);
    vis_rope2d((int)gh, (int)gw, (int)merge, (int)HD, VIS_ROPE_THETA, (float*)(uintptr_t)g_cos,
               (float*)(uintptr_t)g_sin);
    __asm__ volatile("sfence" ::: "memory");

    fd = open(e->vis_weights_path, O_RDONLY);
    if (fd < 0) {
        fail(e, "vision: cannot open %s", e->vis_weights_path);
        goto done;
    }

    // 4. Head: patch_embed (f16) + bilinear pos_embed (f16)
    uint64_t base_off[2] = {0, 0};
    double td = vis_now_s(e);
    if (vis_read_span(fd, vt, 0, 2, wslot[0], &base_off[0])) {
        fail(e, "vision: read head failed");
        goto done;
    }
    disk_s += vis_now_s(e) - td;
    __asm__ volatile("sfence" ::: "memory");

    begin(e);
    dispatch(e, &vk.gemm_f16,
             args(e, "ppppuuu", g_buf, vis_ptr(wslot[0], base_off[0], &vt[0]), vis_ptr(wslot[0], base_off[0], &vt[1]),
                  g_x, N, D, in_dim),
             (D / 64) * ((N + 7) / 8), 64);
    dispatch(e, &vk.pos_add,
             args(e, "ppppu", g_x, vis_ptr(wslot[0], base_off[0], &vt[2]), g_idx4, g_w4, D),
             N, 256);

    if (dbl) {
        if (submit_go(e)) goto done;
        td = vis_now_s(e);
        if (vis_read_span(fd, vt, VIS_HEAD_RECS, VIS_HEAD_RECS + VIS_BLOCK_RECS - 1, wslot[1], &base_off[1])) {
            submit_wait(e);
            fail(e, "vision: read block 0 failed");
            goto done;
        }
        disk_s += vis_now_s(e) - td;
        __asm__ volatile("sfence" ::: "memory");
        if (submit_wait(e)) goto done;
    } else {
        if (submit(e)) goto done;
    }

    // 5. 27 Transformer blocks (double-buffered SSD pread overlapped with GPU compute when dbl != 0)
    int cur = dbl ? 1 : 0;
    for (uint32_t i = 0; i < e->vis_depth; i++) {
        uint32_t b0 = VIS_HEAD_RECS + i * VIS_BLOCK_RECS;
        if (!dbl) {
            td = vis_now_s(e);
            if (vis_read_span(fd, vt, b0, b0 + VIS_BLOCK_RECS - 1, wslot[0], &base_off[0])) {
                fail(e, "vision: read block %u failed", i);
                goto done;
            }
            disk_s += vis_now_s(e) - td;
            __asm__ volatile("sfence" ::: "memory");
        }
        begin(e);
        vis_dispatch_block(e, &vk, wslot[cur], base_off[cur], &vt[b0], g_x, g_h, g_buf, g_cos, g_sin, N);
        if (dbl) {
            int nxt = cur ^ 1;
            if (submit_go(e)) goto done;
            td = vis_now_s(e);
            if (i + 1 < e->vis_depth) {
                uint32_t nb0 = VIS_HEAD_RECS + (i + 1) * VIS_BLOCK_RECS;
                if (vis_read_span(fd, vt, nb0, nb0 + VIS_BLOCK_RECS - 1, wslot[nxt], &base_off[nxt])) {
                    submit_wait(e);
                    fail(e, "vision: read block %u failed", i + 1);
                    goto done;
                }
            } else {
                // Overlap merger (norm + fc1) read with last block!
                if (vis_read_span(fd, vt, m0, m0 + 3, wslot[nxt], &base_off[nxt])) {
                    submit_wait(e);
                    fail(e, "vision: read merger fc1 failed");
                    goto done;
                }
            }
            disk_s += vis_now_s(e) - td;
            __asm__ volatile("sfence" ::: "memory");
            if (submit_wait(e)) goto done;
            cur = nxt;
        } else {
            if (submit(e)) goto done;
        }
    }

    // 6. Merger: LN(x) [N, D] -> viewed as [n_tok, 4*D] -> fc1 (gelu_erf) -> fc2 -> [n_tok, out_hidden]
    uint32_t m_in = D * merge * merge;
    uint32_t m_out = e->vis_out_hidden;
    uint32_t nb8_m = (n_tok + 7) / 8;
    if (!dbl) {
        td = vis_now_s(e);
        if (vis_read_span(fd, vt, m0, m0 + 3, wslot[0], &base_off[0])) {
            fail(e, "vision: read merger fc1 failed");
            goto done;
        }
        disk_s += vis_now_s(e) - td;
        __asm__ volatile("sfence" ::: "memory");
        cur = 0;
    }
    begin(e);
    dispatch(e, &vk.layernorm,
             args(e, "ppppuf", g_x, vis_ptr(wslot[cur], base_off[cur], &vt[m0 + 0]),
                  vis_ptr(wslot[cur], base_off[cur], &vt[m0 + 1]), g_h, D, (double)VIS_LN_EPS),
             N, 256);
    uint64_t m_fc1_w = vis_ptr(wslot[cur], base_off[cur], &vt[m0 + 2]);
    dispatch(e, &vk.gemm_q8i,
             args(e, "ppppppuuuuu", g_h, m_fc1_w, m_fc1_w + vt[m0 + 2].scales,
                  vis_ptr(wslot[cur], base_off[cur], &vt[m0 + 3]), g_x, g_buf, n_tok, m_in, m_in, 2u, 0u),
             (m_in / 64) * nb8_m, 64);

    if (dbl) {
        int nxt = cur ^ 1;
        if (submit_go(e)) goto done;
        td = vis_now_s(e);
        if (vis_read_span(fd, vt, m0 + 4, m0 + 5, wslot[nxt], &base_off[nxt])) {
            submit_wait(e);
            fail(e, "vision: read merger fc2 failed");
            goto done;
        }
        disk_s += vis_now_s(e) - td;
        __asm__ volatile("sfence" ::: "memory");
        if (submit_wait(e)) goto done;
        cur = nxt;
    } else {
        if (submit(e)) goto done;
        td = vis_now_s(e);
        if (vis_read_span(fd, vt, m0 + 4, m0 + 5, wslot[0], &base_off[0])) {
            fail(e, "vision: read merger fc2 failed");
            goto done;
        }
        disk_s += vis_now_s(e) - td;
        __asm__ volatile("sfence" ::: "memory");
        cur = 0;
    }

    begin(e);
    uint64_t m_fc2_w = vis_ptr(wslot[cur], base_off[cur], &vt[m0 + 4]);
    dispatch(e, &vk.gemm_q8i,
             args(e, "ppppppuuuuu", g_buf, m_fc2_w, m_fc2_w + vt[m0 + 4].scales,
                  vis_ptr(wslot[cur], base_off[cur], &vt[m0 + 5]), g_x, g_x, n_tok, m_out, m_in, 0u, 0u),
             (m_out / 64) * nb8_m, 64);
    if (submit(e)) goto done;

    // 7. Copy output [n_tok, out_hidden] float32 to caller-owned heap buffer
    size_t out_bytes = (size_t)n_tok * m_out * sizeof(float);
    float* rows = (float*)malloc(out_bytes);
    if (!rows) {
        fail(e, "vision: OOM for output (%zu B)", out_bytes);
        goto done;
    }
    memcpy(rows, (const void*)(uintptr_t)g_x, out_bytes);
    *out_rows = rows;
    *out_lh = (int)lh;
    *out_lw = (int)lw;
    e->vis_last_ms = (vis_now_s(e) - t_start) * 1000.0;
    e->vis_last_disk_ms = disk_s * 1000.0;
    say("vision: %dx%d -> %dx%d (%ux%u = %u tokens) in %.0f ms (disk %.0f ms, %s)", src_w, src_h, dst_w, dst_h, lh,
        lw, n_tok, e->vis_last_ms, e->vis_last_disk_ms, dbl ? "2x stream" : "1x stream");
    rc = 0;

done:
    if (fd >= 0) close(fd);
    free(resized);
    e->next = saved_next;
    return rc;
}
