// Host test of the 27B's dictation on demand: chat/asr_lend.h (what the dictation takes), chat/engine_asrload.inc
// (the dictation model's loading steps) and chat/engine_asr27.inc (asr27_load, asr27_return), included as engine.c
// includes them.
//
//   asr_lend_test OUTDIR [MODEL_IDX ASR_IDX ASR_NM_IDX]
//     1. the arithmetic: the cache's free blocks, the run of matrices, the dictation in the holes (hand cases and
//        random ones: every tensor whole in one part, nothing over anything else);
//     2. a made-up model in two blocks and a made-up dictation model, in files under OUTDIR: asr27_load, every
//        dictation tensor where its address says, with the file's bytes; everything the model keeps (the cache it
//        stands on, the kept states, the tensors not lent, the second block) untouched; then all that was lent
//        written over, asr27_return, and the model's tensors are the file's again, byte for byte, and the rest as it
//        was. The ways it can go wrong: files missing, no room, a load that is told to stop, a weights file that
//        cannot be read when the memory comes back (and then can);
//     3. with the real indices (the 27B's model.idx, asr.idx, asr_nm.idx): the whole model placed in its two blocks
//        as the engine places it, and for a conversation at several positions, with the system prompt's state, a
//        parked state or neither: the plan stays in the engine's block, off everything the model keeps, and takes
//        the fewest matrices.
// Build: zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/asr_lend_test.c -o build/asr_lend_test.exe
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#define make_dir(p) _mkdir(p)
#undef O_RDONLY
#define O_RDONLY (_O_RDONLY | _O_BINARY)   // (the engine's code opens its files as the console does: as they are)
#else
#include <sys/stat.h>
#define make_dir(p) mkdir(p, 0777)
#endif
#include <unistd.h>
#ifndef O_BINARY
#define O_BINARY 0
#endif

#include "engine.h"

static int fails, checks;
#define CHECK(c)                                                                \
    do {                                                                        \
        checks++;                                                               \
        if (!(c)) fails++, printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
    } while (0)
static int quiet;
void say(const char* fmt, ...) {
    if (quiet) return;
    va_list ap;
    va_start(ap, fmt);
    printf("  (engine) ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
}
static void fail(Engine* e, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->error, sizeof(e->error), fmt, ap);
    va_end(ap);
}
static uint8_t* read_file(const char* path, size_t* size) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t* d = malloc((size_t)sz + 1);
    if (d && fread(d, 1, (size_t)sz, f) != (size_t)sz) free(d), d = NULL;
    fclose(f);
    *size = (size_t)sz;
    return d;
}
static void weights_locate(char* path) { (void)path; }
static uint64_t tsc;
static uint64_t sceKernelReadTsc(void) { return tsc += 1000; }

#include "engine_view.inc"
#include "engine_asrload.inc"

// the MTP head, as engine_spec27.inc tells the dictation about it
static int head_there, head_off, head_on_again, head_from;
static uint64_t head_lo;
static int spec27_lendable(const Engine* e, uint64_t* lo) {
    (void)e;
    *lo = head_lo;
    return head_there;
}
static void spec27_suspend(void) { head_off++; }
static void spec27_resume(Engine* e, int pos) {
    (void)e;
    head_on_again++, head_from = pos;
}
static uint64_t gpu_limit(const Engine* e) {
    return e->pin_buf ? e->pin_buf - (uint64_t)(uintptr_t)e->mem : e->mem_size;
}
void engine_pin_drop(Engine* e) { e->pin_n = 0; }

#include "engine_asr27.inc"

#define MB (1ull << 20)
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return rng;
}
static void fill(uint8_t* p, uint64_t n) {
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v = rnd();
        memcpy(p + i, &v, 8);
    }
    for (; i < n; i++) p[i] = (uint8_t)rnd();
}

// ---- 1. the arithmetic ---------------------------------------------------------------------------------------------

static void t_blocks(void) {
    uint32_t b0, b1;
    lend_blocks(0, 4, 0, 0, &b0, &b1);
    CHECK(b0 == 0 && b1 == 4);
    lend_blocks(1, 4, 0, 0, &b0, &b1);
    CHECK(b0 == 1 && b1 == 4);
    lend_blocks(8192, 4, 24576, 0, &b0, &b1);   // the system prompt's state in the last block
    CHECK(b0 == 1 && b1 == 3);
    lend_blocks(8193, 4, 24576, 0, &b0, &b1);
    CHECK(b0 == 2 && b1 == 3);
    lend_blocks(44, 4, 0, 16384, &b0, &b1);     // a parked state: it begins in the third block
    CHECK(b0 == 1 && b1 == 2);
    lend_blocks(16384, 4, 0, 16384, &b0, &b1);
    CHECK(b0 == b1);
    lend_blocks(20000, 4, 0, 16384, &b0, &b1);  // (it cannot be: a write there drops the parked state. No blocks)
    CHECK(b0 == b1);
    lend_blocks(32768, 4, 0, 0, &b0, &b1);
    CHECK(b0 == b1);
    lend_blocks(100, 2, 0, 0, &b0, &b1);        // 16K: two blocks
    CHECK(b0 == 1 && b1 == 2);
}

static void t_run(void) {
    // five of the largest size: three in a row from 0x10000, one after a gap, one in another block; smaller ones
    uint64_t addr[8] = {0x10000 + 2 * 0x1100, 0x10000, 0x90000, 0x10000 + 0x1100, 0x50000, 0x900000, 0x200, 0};
    uint64_t size[8] = {0x1010, 0x1010, 0x1010, 0x1010, 0x800, 0x2000, 0x1010, 0x1010};
    int idx[8];
    // (0x1010 rounds up to 0x1100: the next one begins there. The tensor at 0x900000 is larger, but outside lo..hi;
    //  the one at 0x200 is below lo; the one at 0 is not in GPU memory)
    int n = lend_run(addr, size, 8, 0x1000, 0x100000, idx, 8);
    CHECK(n == 3 && idx[0] == 1 && idx[1] == 3 && idx[2] == 0);
    CHECK(lend_run(addr, size, 8, 0x1000, 0x100000, idx, 2) == 2);
    CHECK(lend_run(addr, size, 8, 0x1000, 0x1000000, idx, 8) == 1 && idx[0] == 5);   // (now the larger one counts)
    CHECK(lend_run(addr, size, 8, 0x2000000, 0x3000000, idx, 8) == 0);
}

// asr_fit's promises, for a plan that fit: the work memory and every part inside a hole, none over another, every
// tensor whole in one part and found there by its offset.
static void fit_check(const LendHole* hole, int nh, const uint64_t* to, const uint64_t* te, int nt, uint64_t work,
                      const AsrPart* part, int np, uint64_t work_at) {
    uint64_t lo[ASR_PARTS + 1], hi[ASR_PARTS + 1];
    lo[0] = work_at, hi[0] = work_at + work;
    for (int i = 0; i < np; i++) lo[i + 1] = part[i].addr, hi[i + 1] = part[i].addr + (part[i].end - part[i].off);
    int ok = 1;
    for (int i = 0; i <= np; i++) {
        int in = 0;
        for (int h = 0; h < nh; h++) in |= lo[i] >= hole[h].addr && hi[i] <= hole[h].addr + hole[h].size;
        ok &= in && !(lo[i] & 255);
        for (int j = 0; j < i; j++) ok &= hi[i] <= lo[j] || hi[j] <= lo[i];
    }
    for (int i = 0; i < nt; i++) {
        uint64_t a0 = asr_part_addr(part, np, to[i]), a1 = asr_part_addr(part, np, te[i] - 1);
        ok &= a0 && a1 == a0 + (te[i] - 1 - to[i]);
    }
    CHECK(ok);
}

static void t_fit(void) {
    uint64_t to[64], te[64], wa;
    AsrPart part[ASR_PARTS];
    // one hole with room for all of it: it fits, in one part
    for (int i = 0; i < 10; i++) to[i] = (uint64_t)i * 4096, te[i] = to[i] + 4000;
    LendHole one = {0x100000, 3 * 4096 + 10 * 4096 + 8192};
    CHECK(asr_fit(&one, 1, to, te, 10, 3 * 4096, part, ASR_PARTS, &wa) == 1 && wa == 0x100000);
    one.size = 3 * 4096 + 9 * 4096;   // one tensor short
    CHECK(asr_fit(&one, 1, to, te, 10, 3 * 4096, part, ASR_PARTS, &wa) == -1);
    one.size = 4096;                  // no room for the work memory
    CHECK(asr_fit(&one, 1, to, te, 10, 3 * 4096, part, ASR_PARTS, &wa) == -1);
    int fitted = 0;
    for (int round = 0; round < 4000; round++) {
        int nh = 1 + (int)(rnd() % 3), nt = 1 + (int)(rnd() % 60);
        LendHole hole[3];
        uint64_t at = 0x40000000ull;
        for (int h = 0; h < nh; h++) {
            at += (rnd() % 64) * 1024 + 3;   // (holes begin anywhere)
            hole[h].addr = at, hole[h].size = (rnd() % 300) * 1024;
            at += hole[h].size;
        }
        uint64_t off = (rnd() % 4) * 512;
        for (int i = 0; i < nt; i++) {
            to[i] = off, te[i] = off + 1 + rnd() % 20000;
            off = (te[i] + 511) & ~511ull;
        }
        uint64_t work = 256 + (rnd() % 100) * 1024;
        int np = asr_fit(hole, nh, to, te, nt, work, part, ASR_PARTS, &wa);
        if (np > 0) fitted++, fit_check(hole, nh, to, te, nt, work, part, np, wa);
    }
    CHECK(fitted > 400);
    printf("the dictation in the holes: %d random plans that fit, each checked\n", fitted);
}

// ---- 2. a made-up model and a made-up dictation model, lent and put back -------------------------------------------

#define NT_MODEL 24
static Engine E;
static uint8_t *blk1, *blk2, *snap1, *snap2, *wfile;
static uint64_t blk1_size = 160 * MB, blk2_size = 16 * MB, wfile_size;
static char dir[200], wpath[260];
static const char* a_names[64];
static uint64_t a_off[64], a_size[64];
static int a_n;
static uint8_t* afile[2];
static uint64_t afile_size[2];

static void put_file(const char* path, const uint8_t* d, uint64_t n) {
    FILE* f = fopen(path, "wb");
    CHECK(f && fwrite(d, 1, (size_t)n, f) == (size_t)n);
    if (f) fclose(f);
}

// the made-up dictation model: mel, a few tensors of all sizes (and prompt_b for Nemotron), its index and vocabulary
static void make_asr(int nm) {
    static char names[64][32];
    a_n = 0;
    uint64_t off = 0;
    for (int i = 0; i < 40; i++) {
        snprintf(names[i], 32, i == 0 ? "mel" : i == 1 && nm ? "prompt_b" : "w%d", i);
        a_names[i] = names[i];
        a_size[i] = i == 0 ? 128 * 257 * 4 : i == 1 && nm ? 128 * 2048 * 2 : 4096 + rnd() % (3 * MB / 2);
        a_off[i] = off;
        off = (off + a_size[i] + 511) & ~511ull;
        a_n++;
    }
    afile_size[nm] = off;
    afile[nm] = malloc(off);
    fill(afile[nm], off);
    char p[260], wp[128];
    snprintf(wp, sizeof(wp), "%s/%s", dir, nm ? "nm.bin" : "pk.bin");
    put_file(wp, afile[nm], off);
    uint8_t* idx = calloc(1, 144 + 64 * (size_t)a_n);
    memcpy(idx, nm ? "NASR" : "PASR", 4);
    uint32_t n32 = (uint32_t)a_n;
    memcpy(idx + 4, &n32, 4);
    memcpy(idx + 8, wp, strlen(wp));
    memcpy(idx + 136, &off, 8);
    for (int i = 0; i < a_n; i++) {
        uint8_t* r = idx + 144 + i * 64;
        memcpy(r, a_names[i], strlen(a_names[i]));
        memcpy(r + 32, &a_off[i], 8), memcpy(r + 40, &a_size[i], 8);
    }
    snprintf(p, sizeof(p), "%s/%s", dir, nm ? "asr_nm.idx" : "asr.idx");
    put_file(p, idx, 144 + 64 * (size_t)a_n);
    free(idx);
    uint8_t voc[8 + 3 * 3] = {'P', 'V', 'O', 'C', 3, 0, 0, 0, 1, 0, 'a', 1, 0, 'b', 1, 0, 'c'};
    snprintf(p, sizeof(p), "%s/%s", dir, nm ? "asr_nm_vocab.bin" : "asr_vocab.bin");
    put_file(p, voc, sizeof(voc));
}

static void make_kernels(void) {   // three kernels, one under a name the model's set already has
    uint8_t d[12 + 3 * 52 + 1024] = {'P', 'K', 'R', 'N'};
    uint32_t n = 3, text = 1024;
    memcpy(d + 4, &n, 4), memcpy(d + 8, &text, 4);
    const char* names[3] = {"mm_q4i", "embed_q4i", "lstm_cell"};
    for (uint32_t i = 0; i < 3; i++) {
        uint32_t entry = i * 256;
        memcpy(d + 12 + i * 52, names[i], strlen(names[i]));
        memcpy(d + 12 + i * 52 + 32, &entry, 4);
    }
    for (int i = 0; i < 1024; i++) d[12 + 3 * 52 + i] = (uint8_t)(i * 7 + 1);
    char p[260];
    snprintf(p, sizeof(p), "%s/kernels_asr.bin", dir);
    put_file(p, d, sizeof(d));
}

// The engine's block: [0, 1) MiB kernels and the like; the cache, 4 blocks of 8 MiB from 1 MiB; [33, 36) the rings and
// the state; the weights from 36 MiB: 8 matrices of 6 MiB in a row, 6 of 2 MiB, small ones; the head's buffers and its
// 2 tensors from 97 MiB to 101; then the free tail. The second block: 2 tensors of 7 MiB (larger than any here).
static void make_model(void) {
    // (both blocks begin on a page, as the console's do: the engine's addresses are in steps of 256 bytes)
    blk1 = (uint8_t*)(((uintptr_t)malloc(blk1_size + 4096) + 4095) & ~(uintptr_t)4095);
    blk2 = (uint8_t*)(((uintptr_t)malloc(blk2_size + 4096) + 4095) & ~(uintptr_t)4095);
    snap1 = malloc(blk1_size), snap2 = malloc(blk2_size);
    fill(blk1, blk1_size), fill(blk2, blk2_size);
    memset(&E, 0, sizeof(E));
    E.t27 = 1, E.whole = 1, E.tsc_freq = 1000000;
    E.mem = blk1, E.mem_size = blk1_size, E.blk2 = blk2, E.blk2_size = blk2_size;
    E.kv_all = (uint64_t)(uintptr_t)blk1 + 1 * MB, E.tq_split = 8 * MB, E.max_seq = 32768;
    E.n_tensors = 20, E.ext_recs = 2, E.mtp_recs = 2;
    E.t = calloc(NT_MODEL, sizeof(Tensor));
    uint64_t at = 36 * MB, b1 = (uint64_t)(uintptr_t)blk1, b2 = (uint64_t)(uintptr_t)blk2;
    for (int i = 0; i < 20; i++) {   // (their numbers are not in the order of their addresses: 19 - i)
        uint64_t size = i < 8 ? 6 * MB : i < 14 ? 2 * MB : 100000 + (uint64_t)i * 1000;
        E.t[19 - i].size = size, E.t[19 - i].gpu = b1 + at;
        at = (at + size + 255) & ~255ull;
    }
    CHECK(at < 97 * MB);
    E.t[20].size = E.t[21].size = 7 * MB, E.t[20].gpu = b2, E.t[21].gpu = b2 + 7 * MB;   // the extension's, second block
    E.t[22].size = E.t[23].size = 1 * MB, E.t[22].gpu = b1 + 99 * MB, E.t[23].gpu = b1 + 100 * MB;   // the head's
    E.next = 101 * MB;
    head_lo = 97 * MB;
    // the file: the tensors in another order, with gaps
    uint64_t off = 4096;
    static const int order[NT_MODEL] = {20, 3, 19, 22, 7, 0, 12, 21, 5, 23, 1, 14, 9, 2, 17, 4, 11, 6, 8, 10, 13, 15, 16, 18};
    for (int k = 0; k < NT_MODEL; k++) {
        E.t[order[k]].off = off;
        off = (off + E.t[order[k]].size + 4095) & ~4095ull;
    }
    wfile_size = off, wfile = malloc(off);
    fill(wfile, off);
    snprintf(wpath, sizeof(wpath), "%s/model.bin", dir);
    put_file(wpath, wfile, off);
    snprintf(E.weights_path, sizeof(E.weights_path), "%s", wpath);
    for (int i = 0; i < NT_MODEL; i++) memcpy((void*)(uintptr_t)E.t[i].gpu, wfile + E.t[i].off, E.t[i].size);
    E.nk = 2;
    snprintf(E.k[0].name, 32, "embed_q4i"), snprintf(E.k[1].name, 32, "copy_f32");
    E.k[0].addr = 0x1234;
    memcpy(snap1, blk1, blk1_size), memcpy(snap2, blk2, blk2_size);
}

static int model_whole(void) {   // every tensor of the model has the file's bytes
    for (int i = 0; i < NT_MODEL; i++)
        if (memcmp((void*)(uintptr_t)E.t[i].gpu, wfile + E.t[i].off, E.t[i].size)) return 0;
    return 1;
}

// What the model keeps while memory is lent, as offsets in the engine's block (pairs lo, hi): everything but the cache
// blocks nothing stands on, the head's memory (when it is lent), the tail and the matrices lent.
static int kept(uint64_t (*r)[2], int keep, int snap, int park, int head, int k_lent) {
    int n = 0;
    uint32_t b0 = (uint32_t)(keep + 8191) / 8192, b1 = park ? 2 : snap ? 3 : 4;
    if (b0 > b1) b0 = b1;
    r[n][0] = 0, r[n++][1] = 1 * MB + b0 * 8 * MB;             // the start of the block, the cache the model stands on
    r[n][0] = 1 * MB + b1 * 8 * MB, r[n++][1] = 36 * MB;       // the kept states' blocks, the rings and the state
    uint64_t b = (uint64_t)(uintptr_t)blk1;
    for (int i = 0; i < 20; i++) {
        int lent = 0;
        for (int j = 0; j < k_lent; j++) lent |= E.a27_lent[j] == (uint32_t)i;
        if (!lent) r[n][0] = E.t[i].gpu - b, r[n++][1] = E.t[i].gpu - b + E.t[i].size;
    }
    if (!head) r[n][0] = 97 * MB, r[n++][1] = 101 * MB;
    r[n][0] = blk1_size - 1 * MB, r[n++][1] = blk1_size;       // the margin
    return n;
}

static int same_kept(uint64_t (*r)[2], int n) {
    for (int i = 0; i < n; i++)
        if (memcmp(blk1 + r[i][0], snap1 + r[i][0], r[i][1] - r[i][0])) return 0;
    return !memcmp(blk2, snap2, blk2_size);
}

static void scribble(uint64_t (*r)[2], int n) {   // everything the model does not keep, written over
    uint8_t* mask = calloc(1, blk1_size >> 8);
    for (int i = 0; i < n; i++)
        for (uint64_t p = r[i][0] >> 8; p < (r[i][1] + 255) >> 8; p++) mask[p] = 1;
    for (uint64_t p = 0; p < blk1_size >> 8; p++)
        if (!mask[p]) memset(blk1 + (p << 8), 0xA5, 256);
    free(mask);
}

static void t_round(int keep, int snap, int park, int head, int nm, int want_k_max) {
    E.kv_high = keep, E.snap_n = snap ? 44 : 0, E.snap_floor = 24576, E.park_n = park ? 44 : 0, E.park_floor = 16384;
    head_there = head, head_off = head_on_again = 0;
    E.pin_n = 44;
    memcpy(blk1, snap1, blk1_size);
    int r = asr27_load(&E, dir, nm ? ASR_NEMOTRON : ASR_PARAKEET, nm ? 5 : 0);
    CHECK(r == 0 && asr27_busy(&E) == 1 && E.asr.ready && E.a27_head == head && head_off == head);
    CHECK(E.pin_n == (head ? 0 : 44));
    CHECK(E.a27_n <= want_k_max && E.asr.max_frames == ASR27_FRAMES);
    if (r) {
        printf("  asr27_load: %s\n", E.error);
        return;
    }
    static uint64_t rg[64][2];
    int n = kept(rg, keep, snap, park, head, E.a27_n);
    CHECK(same_kept(rg, n));   // nothing the model keeps was written
    // the dictation's tensors: where their address says, with the file's bytes; its filter bank's copy; its kernels
    uint64_t b = (uint64_t)(uintptr_t)blk1;
    for (uint32_t i = 0; i < E.asr.nt; i++) {
        const AsrTensor* t = &E.asr.t[i];
        uint64_t at = AW(&E, t->name);
        CHECK(at >= b && at + t->size <= b + blk1_size && !memcmp((void*)(uintptr_t)at, afile[nm] + t->off, t->size));
    }
    CHECK(!memcmp(E.asr.mel, afile[nm], 128 * 257 * 4));
    CHECK(E.nk == 4 && !strcmp(E.k[2].name, "mm_q4i") && !strcmp(E.k[3].name, "lstm_cell") && E.k[0].addr == 0x1234);
    CHECK(E.k[3].addr == E.k[2].addr + 512 && ((uint8_t*)(uintptr_t)E.k[2].addr)[1] == 8);
    CHECK(E.asr.sub_a > E.k[3].addr && E.asr.ws_end > E.asr.sub_a && E.asr.dummy > E.asr.ws_begin);
    for (int i = 0; i < E.asr.n_part; i++) {   // the work memory is over no part
        uint64_t p0 = E.asr.part[i].addr, p1 = p0 + E.asr.part[i].end - E.asr.part[i].off;
        CHECK(E.asr.dummy + 2560 <= p0 || p1 <= E.k[2].addr);
    }
    int k = E.a27_n, parts = E.asr.n_part;
    scribble(rg, n);
    CHECK(!model_whole() || (k == 0 && !head));
    r = asr27_return(&E);
    CHECK(r == 0 && asr27_busy(&E) == 0 && !E.asr.ready && E.nk == 2 && !E.a27_n);
    CHECK(model_whole() && same_kept(rg, n));
    // the head: not on again by itself, but at the model's next run, from the position it writes; and once only
    CHECK(head_on_again == 0 && E.a27_head == head);
    asr27_head_back(&E, keep + 3);
    CHECK(head_on_again == head && (!head || head_from == keep + 3) && !E.a27_head);
    asr27_head_back(&E, keep + 9);
    CHECK(head_on_again == head && (!head || head_from == keep + 3));
    E.pin_n = 0;
    printf("%-9s conversation at %5d, %s, head %s: %d matrices lent, %d parts; the model whole again\n",
           nm ? "Nemotron" : "Parakeet", keep, snap ? "prompt state" : park ? "parked state" : "no kept state",
           head ? "lent" : "kept", k, parts);
}

static void t_wrong(void) {
    E.kv_high = 100, E.snap_n = 44, E.park_n = 0, head_there = 1;
    memcpy(blk1, snap1, blk1_size);
    char p[260], q[260];
    quiet = 1;
    // the dictation's kernels missing; then its weights cut short: nothing is lent
    snprintf(p, sizeof(p), "%s/kernels_asr.bin", dir), snprintf(q, sizeof(q), "%s/kernels_asr.off", dir);
    remove(q);
    CHECK(!rename(p, q));
    CHECK(asr27_load(&E, dir, ASR_PARAKEET, 0) == -1 && !asr27_busy(&E) && !memcmp(blk1, snap1, blk1_size));
    CHECK(!rename(q, p));
    snprintf(p, sizeof(p), "%s/pk.bin", dir);
    put_file(p, afile[0], afile_size[0] - 1);
    CHECK(asr27_load(&E, dir, ASR_PARAKEET, 0) == -1 && !asr27_busy(&E) && !memcmp(blk1, snap1, blk1_size));
    put_file(p, afile[0], afile_size[0]);
    // not the whole model, or no second block
    E.whole = 0;
    CHECK(asr27_load(&E, dir, ASR_PARAKEET, 0) == -1 && !asr27_busy(&E));
    E.whole = 1;
    // no room: the conversation fills the cache, the tail is taken, the matrices are too few for the work memory
    uint64_t next = E.next;
    E.kv_high = 32768, E.snap_n = 0, head_there = 0, E.next = blk1_size - 2 * MB;
    CHECK(asr27_load(&E, dir, ASR_PARAKEET, 0) == -1 && !asr27_busy(&E) && !memcmp(blk1, snap1, blk1_size));
    E.kv_high = 100, E.snap_n = 44, head_there = 1, E.next = next;
    // told to stop while it loads: what was lent comes back
    E.a27_cancel = 1;
    CHECK(asr27_load(&E, dir, ASR_PARAKEET, 0) == -1 && !asr27_busy(&E) && !E.a27_cancel && model_whole());
    CHECK(E.nk == 2 && !E.asr.ready);
    // lent twice: the second is refused, the first stands
    CHECK(asr27_load(&E, dir, ASR_PARAKEET, 0) == 0 && asr27_busy(&E) == 1);
    CHECK(asr27_load(&E, dir, ASR_NEMOTRON, 5) == -1 && asr27_busy(&E) == 1 && E.asr.ready);
    // the model's file cannot be read when the memory comes back: the model stays shut; then it can: whole again
    for (int i = 0; i < E.a27_n; i++) memset((void*)(uintptr_t)E.t[E.a27_lent[i]].gpu, 0x5A, E.t[E.a27_lent[i]].size);
    CHECK(E.a27_n > 0 && !model_whole());
    snprintf(q, sizeof(q), "%s/model.off", dir);
    remove(q);
    CHECK(!rename(wpath, q));
    CHECK(asr27_return(&E) == -1 && asr27_busy(&E) == 3 && !E.asr.ready);
    CHECK(!rename(q, wpath));
    CHECK(asr27_return(&E) == 0 && asr27_busy(&E) == 0 && model_whole());
    CHECK(asr27_return(&E) == 0);   // (nothing lent: nothing to do)
    // a second dictation before the model ran again: the head's memory goes with it again, and the head is switched
    // on once, by the run after the second; never while memory is lent
    head_off = head_on_again = 0;
    CHECK(E.a27_head == 1);
    CHECK(asr27_load(&E, dir, ASR_NEMOTRON, 5) == 0 && E.a27_head == 1 && head_off == 1);
    asr27_head_back(&E, 500);
    CHECK(head_on_again == 0 && E.a27_head == 1);
    CHECK(asr27_return(&E) == 0 && model_whole() && head_on_again == 0);
    asr27_head_back(&E, 500);
    CHECK(head_on_again == 1 && head_from == 500 && !E.a27_head);
    quiet = 0;
    printf("files missing, no room, a load told to stop, a file that cannot be read back: the model whole each time\n");
}

// ---- 3. the real indices -------------------------------------------------------------------------------------------

static int read_idx(Engine* e, const char* path) {   // model.idx as load_index reads a 27B one (as ext_load_test)
    size_t size;
    uint8_t* d = read_file(path, &size);
    if (!d || memcmp(d, "PMT5", 4)) return -1;
    uint32_t v[10], x[16];
    memcpy(v, d + 4, 40);
    e->n_layers = v[0], e->hidden = v[1], e->vocab = v[6];
    memcpy(&e->weights_size, d + 180, 8);
    memcpy(&e->n_tensors, d + 188, 4);
    memcpy(x, d + 192, 64);
    e->full_mask = x[5] | (uint64_t)x[6] << 32;
    e->packs = (x[8] >> 5) & 1;
    e->head_res = x[10], e->n_groups = x[11], e->gdn_n = x[12];
    e->win = e->win_idx = x[14], e->win_fa = x[15];
    uint32_t n_ext = (x[8] >> 6) & 1 ? t27_ext_count(d, size, 256 + (size_t)e->n_tensors * 36) : 0;
    size_t mtp_at = 256 + (size_t)e->n_tensors * 36 + 48 + (size_t)n_ext * 36;
    uint32_t n_mtp = n_ext && ((x[8] >> 7) & 1) ? t27_mtp_count(d, size, mtp_at) : 0;
    e->layer_base = calloc(e->n_layers, 4);
    for (uint32_t i = 0, b = 2; i < e->n_layers; i++) {
        e->layer_base[i] = b;
        b += (e->full_mask >> i & 1) ? 8 : e->gdn_n;
    }
    e->t = calloc(e->n_tensors + n_ext + n_mtp, sizeof(Tensor));
    for (uint32_t i = 0; i < e->n_tensors; i++) {
        const uint8_t* r = d + 256 + (size_t)i * 36;
        memcpy(&e->t[i].off, r, 8), memcpy(&e->t[i].size, r + 8, 8), memcpy(&e->t[i].rows, r + 16, 4);
        memcpy(&e->t[i].cols, r + 20, 4), memcpy(&e->t[i].scales, r + 24, 8), memcpy(&e->t[i].fmt, r + 32, 4);
    }
    e->t27_extra = e->n_tensors - (e->packs ? 8 : 5);
    e->head_idx = e->t27_extra - 1;
    e->core.n_layers = e->n_layers, e->core.full_mask = e->full_mask, e->core.layer_base = e->layer_base;
    e->core.head_idx = e->head_idx, e->core.head_res = e->head_res, e->core.n_groups = e->n_groups;
    e->core.packs = e->packs;
    int r = n_ext ? t27_ext_read(e, d, size, 256 + (size_t)e->n_tensors * 36) : 0;
    if (e->ext_recs) e->whole_base = calloc(e->n_layers + e->ext_n_layers, 4);
    if (!r && n_mtp) r = t27_mtp_read(e, d, size, mtp_at);
    free(d);
    return r;
}

static int read_asr_idx(const char* path, uint64_t** to, uint64_t** te, uint64_t* total) {
    size_t size;
    uint8_t* d = read_file(path, &size);
    if (!d || (memcmp(d, "PASR", 4) && memcmp(d, "NASR", 4))) return -1;
    uint32_t n;
    memcpy(&n, d + 4, 4);
    memcpy(total, d + 136, 8);
    *to = malloc(n * 8), *te = malloc(n * 8);
    for (uint32_t i = 0; i < n; i++) {
        uint64_t off, sz;
        memcpy(&off, d + 144 + i * 64 + 32, 8), memcpy(&sz, d + 144 + i * 64 + 40, 8);
        uint32_t j = i;
        for (; j > 0 && (*to)[j - 1] > off; j--) (*to)[j] = (*to)[j - 1], (*te)[j] = (*te)[j - 1];
        (*to)[j] = off, (*te)[j] = off + sz;
    }
    for (uint32_t i = 1; i < n; i++)
        if ((*te)[i] < (*te)[i - 1]) (*te)[i] = (*te)[i - 1];
    free(d);
    return (int)n;
}

static void t_real(const char* model_idx, const char* asr_idx, const char* nm_idx) {
    static Engine R;
    memset(&R, 0, sizeof(R));
    CHECK(read_idx(&R, model_idx) == 0 && R.ext_recs && R.mtp_recs);
    // the whole model at 32K with a second block of 512 MiB, as the console has it: a block of 5038 MiB whose first
    // 292 MiB are the kernels, the cache (4 blocks of 50 MiB from 9 MiB on), the rings, the state and the work zones
    uint64_t base = 1ull << 40, S = 52428800;
    R.blk2 = (uint8_t*)(uintptr_t)(1ull << 41), R.blk2_size = 512 * MB;
    R.win = R.win_idx;
    t27_layout_first(&R, 1, 32768);
    R.mem = (uint8_t*)(uintptr_t)base, R.mem_size = 5038 * MB, R.next = 292 * MB + MB / 10;
    CHECK(R.whole && R.max_seq == 32768 && engine_place(&R) == 0);
    uint64_t after_model = R.next;
    R.next += (uint64_t)((14.7 + 6.55 * 4) * 1048576.0);   // the head's buffers and cache (engine_spec27.inc)
    uint64_t hlo = (after_model + 255) & ~255ull;
    CHECK(engine_place_head(&R) == 0);
    printf("the real model: %u MiB of the engine's block used with the head, %u free; second block %u of 512 MiB\n",
           (unsigned)(R.next >> 20), (unsigned)((R.mem_size - R.next) >> 20), (unsigned)(R.blk2_next >> 20));
    uint32_t m = R.n_tensors + R.ext_recs;
    uint64_t head_w = 0;   // the head's weights in the engine's block: read again when its memory was lent
    for (uint32_t i = m; i < m + R.mtp_recs; i++)
        if (R.t[i].gpu >= base && R.t[i].gpu < base + R.mem_size) head_w += R.t[i].size;
    CHECK(head_w > 0 && hlo + head_w <= R.next);
    printf("the head's weights in the engine's block: %.1f MiB, read again with the matrices\n", head_w / 1048576.0);
    uint64_t *ma = malloc(m * 8), *ms = malloc(m * 8);
    for (uint32_t i = 0; i < m; i++) ma[i] = R.t[i].gpu, ms[i] = R.t[i].size;
    uint64_t work = 40192 + (256u << 10) + (uint64_t)ASR27_FRAMES * 143360 + (64u << 10);   // (as asr27_load counts it)
    static const int poss[] = {0, 44, 4000, 8192, 8193, 12000, 16384, 16385, 24575, 24577, 32767};
    static const char* state_names[] = {"no kept state", "prompt state", "parked state"};
    for (int nm = 0; nm < 2; nm++) {
        uint64_t *to, *te, total;
        int nt = read_asr_idx(nm ? nm_idx : asr_idx, &to, &te, &total);
        CHECK(nt > 0);
        if (nt <= 0) continue;
        printf("%s: %d tensors, %.2f MiB of weights, %.2f of work memory\n", nm ? "Nemotron" : "Parakeet", nt,
               total / 1048576.0, work / 1048576.0);
        for (int state = 0; state < 3; state++)
            for (unsigned pi = 0; pi < sizeof(poss) / sizeof(poss[0]); pi++) {
                int pos = poss[pi];
                // (a write from the state's floor on drops the state: such a conversation has none)
                if ((state == 1 && pos > 24576) || (state == 2 && pos > 16384)) continue;
                for (int head = 1; head >= 0; head--) {
                    LendState st = {base, R.mem_size, R.next, base + 9 * MB, S, 4, (uint32_t)pos,
                                    state == 1 ? 24576 : 0, state == 2 ? 16384 : 0, head, hlo, 1 * MB};
                    LendPlan pl;
                    int r = lend_plan(&st, ma, ms, (int)m, to, te, nt, work, &pl);
                    CHECK(r == 0);
                    if (r) continue;
                    fit_check(pl.hole, pl.nh, to, te, nt, work, pl.part, pl.np, pl.work_at);
                    // every hole in the engine's block and off what the model keeps
                    uint32_t b0 = (uint32_t)(pos + 8191) / 8192, b1 = state == 2 ? 2 : state == 1 ? 3 : 4;
                    int ok = 1;
                    for (int h = 0; h < pl.nh; h++) {
                        uint64_t lo = pl.hole[h].addr, hi = lo + pl.hole[h].size;
                        ok &= lo >= base && hi <= base + R.mem_size - 1 * MB;
                        int cache = lo >= base + 9 * MB && hi <= base + 9 * MB + 4 * S;
                        int tail = lo >= base + (head ? hlo : R.next) && hi <= base + R.mem_size;
                        int mats = h == pl.nh - 1 && pl.k > 0;
                        ok &= cache || tail || mats;
                        if (cache) ok &= lo >= base + 9 * MB + b0 * S && hi <= base + 9 * MB + b1 * S;
                        for (uint32_t i = 0; i < m + R.mtp_recs; i++) {   // over no tensor but the ones lent
                            uint64_t t0 = R.t[i].gpu, t1 = t0 + R.t[i].size;
                            if (!t0 || t1 <= lo || hi <= t0) continue;
                            int lent = i >= m ? head : 0;
                            for (int j = 0; j < pl.k; j++) lent |= pl.run[j] == (int)i;
                            ok &= lent;
                        }
                    }
                    for (int j = 0; j < pl.k; j++) ok &= ma[pl.run[j]] >= base && ma[pl.run[j]] < base + R.mem_size;
                    CHECK(ok);
                    if (pl.k > 0) {   // the fewest matrices: one less does not fit
                        LendPlan less;
                        uint64_t keep_size = ms[pl.run[pl.k - 1]];
                        ms[pl.run[pl.k - 1]] = keep_size - 256;   // (out of the run: it stops one short)
                        CHECK(lend_plan(&st, ma, ms, (int)m, to, te, nt, work, &less) != 0 || less.k >= pl.k);
                        ms[pl.run[pl.k - 1]] = keep_size;
                    }
                    CHECK(pl.k <= (head ? 8 : 11));
                    uint64_t back = 0;
                    for (int j = 0; j < pl.k; j++) back += ms[pl.run[j]];
                    if (head == 1 || pi == 1)
                        printf("  conversation at %5d, %-13s, head %s: %d matrices (%3u MiB to read back), %d parts\n",
                               pos, state_names[state], head ? "lent" : "kept", pl.k, (unsigned)(back >> 20), pl.np);
                }
            }
        free(to), free(te);
    }
    free(ma), free(ms);
}

int main(int argc, char** argv) {
    if (argc != 2 && argc != 5) {
        printf("usage: asr_lend_test OUTDIR [MODEL_IDX ASR_IDX ASR_NM_IDX]\n");
        return 2;
    }
    snprintf(dir, sizeof(dir), "%s", argv[1]);
    make_dir(dir);   // (it may be there already)
    (void)AWf;
    t_blocks();
    t_run();
    t_fit();
    quiet = 1;
    make_model();
    make_kernels();
    make_asr(0), make_asr(1);
    static const int keeps[] = {44, 8192, 8193, 16385, 24577, 32768};
    for (int nm = 0; nm < 2; nm++)
        for (unsigned i = 0; i < sizeof(keeps) / sizeof(keeps[0]); i++)
            for (int state = 0; state < 3; state++) {
                if ((state == 1 && keeps[i] > 24576) || (state == 2 && keeps[i] > 16384)) continue;
                t_round(keeps[i], state == 1, state == 2, 1, nm, 8);
                if (i == 0 || i == 5) t_round(keeps[i], state == 1, state == 2, 0, nm, 8);
            }
    quiet = 0;
    t_wrong();
    if (argc == 5) t_real(argv[2], argv[3], argv[4]);
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
