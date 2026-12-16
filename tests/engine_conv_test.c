// Host test of chat/engine_conv.inc, the engine's side of the conversation on the disk: the memory that holds the
// attention cache of a range of positions (the 9B's 4-bit TurboQuant cache in blocks of 8192, laid out here as
// engine_init lays it out, small).
//  - the runs of a range cover every byte of its positions once and no byte of any other position, whatever the
//    range: inside a block, across blocks, the whole context (each byte's position worked out here the other way
//    round, from its offset);
//  - through the real files (chat/conv_disk.c): positions kept, the cache wiped, read back: the same bytes at the
//    same places, nothing else written;
//  - caches that are not kept say so (0 bytes per position): the 27B's, other bit widths, no TurboQuant;
//  - what names the model changes with the model's index, the weights file, the cache's shape, the state's size and
//    the app's version;
//  - the hash of the weights file's pieces: the same for the same bytes, another one when a byte of a piece or the
//    file's length changes, whatever the file's size; a file that cannot be read turns the keeping off.
// Build and run (from the repository's root):
//   zig cc -std=gnu99 -Wall -Wextra -g -O1 -fsanitize=undefined -I chat tests/engine_conv_test.c chat/conv_disk.c
//   -o build/engine_conv_test.exe && build/engine_conv_test.exe build
// The argument is a scratch folder for the files (about 5 MiB, removed at the end).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine.h"

static int checks, fails;
#define CHECK(c)                                                                \
    do {                                                                        \
        checks++;                                                               \
        if (!(c)) fails++, printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
    } while (0)

static uint64_t state_size = 5000;
static uint64_t park_size;
uint64_t engine_state_size(const Engine* e) {
    (void)e;
    return state_size;
}
uint64_t engine_park_bytes(const Engine* e) {
    (void)e;
    return park_size;
}
#include "engine_conv.inc"

// ---- a small engine: 8 layers, 3 of them full attention, 2 kv heads of 16 dimensions, 16384 positions -----------
#define N_KV 2
#define HD 16
#define N_FULL 3
#define BLOCKS 2
static Engine e;
static char weights[129];   // (a weights file of this test's own)
static uint64_t kc[16], vc[16];
static uint8_t *mem, *seen;
static uint64_t kbk, kbv, S, mem_size, ring_bytes, v_codes;

static void lay_out_model(int t27) {   // (as engine_init)
    memset(&e, 0, sizeof(e));
    e.qwen35 = 1, e.tq = 1, e.kv_kbits = 4, e.kv_vbits = 4;
    e.n_layers = 8, e.n_kv = N_KV, e.head_dim = HD, e.max_seq = BLOCKS * 8192;
    e.full_mask = 1u << 1 | 1u << 4 | 1u << 7;
    if (t27) {
        e.t27 = 1, e.kv_kbits = 3, e.kv_vbits = 3, e.head_dim = 256;
        e.n_layers = 16, e.win = 64, e.win_ring = 128, e.win_layers = 0x7f04;
        e.full_mask |= e.win_layers;
    }
    e.kc = kc, e.vc = vc;
    snprintf(e.weights_path, sizeof(e.weights_path), "%s", weights);
    kbk = (uint64_t)e.n_kv * 8192 * (e.head_dim * e.kv_kbits / 8 + 4);
    kbv = (uint64_t)e.n_kv * 8192 * (e.head_dim * e.kv_vbits / 8 + 4);
    S = (N_FULL * (kbk + kbv) + 255) & ~255ull;
    v_codes = t27 ? N_KV * 96 : N_KV * (HD / 2);
    ring_bytes = t27 ? 2 * 128 * (96 + 4) * N_KV : 0;
    park_size = ((state_size + 255) & ~255ull) + 8 * ring_bytes;
    uint64_t bytes = BLOCKS * S + 8 * ring_bytes;
    if (bytes != mem_size) {
        free(mem), free(seen);
        mem_size = bytes, mem = malloc(mem_size), seen = malloc(mem_size);
    }
    e.tq_split = S;
    for (uint32_t i = 0, j = 0, w = 0; i < e.n_layers; i++)
        if (e.win_layers >> i & 1) {
            kc[i] = (uint64_t)(uintptr_t)mem + BLOCKS * S + w * ring_bytes;
            vc[i] = kc[i] + ring_bytes / 2;
            w++;
        } else if (e.full_mask >> i & 1) {
            kc[i] = (uint64_t)(uintptr_t)mem + j * (kbk + kbv);
            vc[i] = kc[i] + kbk;
            j++;
        }
}
static void lay_out(void) { lay_out_model(0); }

// The position a byte of the cache belongs to, from its offset (shaders/attn_tq.h's layout read the other way round);
// -1: padding at the end of a block
static int pos_of(uint64_t off) {
    if (off >= BLOCKS * S) return -1;   // (the rings)
    uint64_t b = off / S, o = off % S;
    if (o >= N_FULL * (kbk + kbv)) return -1;
    o %= kbk + kbv;
    uint64_t p;
    if (o < kbk) p = o / 4 % 8192;   // (k: rows of 8192 words, then rows of 8192 scales)
    else if (o - kbk < 8192 * v_codes) p = (o - kbk) / v_codes;   // (v: the codes by position)
    else p = (o - kbk - 8192 * v_codes) / (N_KV * 4);            // (then its scales)
    return (int)(b * 8192 + p);
}

static uint64_t run_bytes;
static int bad_run;
static int mark(void* io, void* addr, uint64_t bytes) {
    (void)io;
    uintptr_t off = (uintptr_t)addr - (uintptr_t)mem;
    if (off > mem_size || bytes > mem_size - off) return bad_run = 1;
    for (uint64_t i = 0; i < bytes; i++) seen[off + i]++;
    run_bytes += bytes;
    return 0;
}

static void range(uint32_t pos0, uint32_t n) {
    memset(seen, 0, mem_size);
    run_bytes = 0, bad_run = 0;
    CHECK(engine_conv_runs(&e, pos0, n, mark, NULL) == 0 && !bad_run);
    CHECK(run_bytes == (uint64_t)n * engine_conv_pos_bytes(&e));
    uint64_t wrong = 0;
    for (uint64_t off = 0; off < mem_size; off++) {
        int p = pos_of(off);
        wrong += seen[off] != (p >= (int)pos0 && p < (int)(pos0 + n));
    }
    CHECK(wrong == 0);   // every byte of those positions once, no other byte
}

static uint32_t mix(uint32_t h, uint32_t v) {
    h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h * 0x85ebca6bu;
}
static void fill(uint32_t seed) {
    for (uint64_t off = 0; off < mem_size; off++) mem[off] = (uint8_t)(mix(seed, (uint32_t)off) >> 13);
}

static void test_runs(void) {
    lay_out();
    CHECK(engine_conv_pos_bytes(&e) == N_FULL * N_KV * (HD + 8));
    CHECK((uint64_t)engine_conv_pos_bytes(&e) * 8192 == N_FULL * (kbk + kbv));   // (a block is its positions)
    range(0, 1);
    range(0, 8192);
    range(5, 700);
    range(8191, 1);
    range(8191, 2);          // across the blocks
    range(8000, 1000);
    range(8192, 8192);
    range(0, 16384);         // the whole context
    range(16383, 1);
    CHECK(engine_conv_runs(&e, 16000, 385, mark, NULL) == -1);   // past the context
}

static void test_files(const char* dir, int t27) {
    char prefix[400];
    snprintf(prefix, sizeof(prefix), "%s/engine_conv_test_", dir);
    lay_out_model(t27);
    ConvSig sig;
    engine_conv_sig(&e, "1.21", &sig);
    Conv cv;
    conv_open(&cv, prefix, 2, 64ull << 20, 0, &sig);
    for (int s = 0; s < CONV_SLOTS_MAX; s++) conv_drop(&cv, s);
    static uint32_t ids[16384];
    uint8_t *state = malloc(sig.state_bytes), *back = malloc(sig.state_bytes);
    for (uint32_t i = 0; i < 16384; i++) ids[i] = mix(9, i) % 60000;
    for (uint32_t i = 0; i < sig.state_bytes; i++) state[i] = (uint8_t)(mix(11, i) >> 5);
    const uint32_t first = 9000, more = 12345;   // (past the first block; then a turn more)
    uint8_t* want = malloc(mem_size);
    fill(1);
    memcpy(want, mem, mem_size);
    CHECK(conv_save(&cv, ids, first, state, engine_conv_runs, &e) == 0);
    for (int turn = 0; turn < 2; turn++) {
        uint32_t n = turn ? more : first, at;
        if (turn) CHECK(conv_save(&cv, ids, more, state, engine_conv_runs, &e) == 0);   // (only positions 9000..)
        memset(mem, 0xEE, mem_size);
        memset(back, 0, sig.state_bytes);
        CHECK(conv_find(&cv, ids, 16000, 16000, &at) == 0 && at == n);
        CHECK(conv_load(&cv, 0, back, engine_conv_runs, &e) == 0);
        CHECK(!memcmp(back, state, sig.state_bytes));
        uint64_t wrong = 0;
        for (uint64_t off = 0; off < mem_size; off++) {
            int p = pos_of(off);
            wrong += mem[off] != (p >= 0 && p < (int)n ? want[off] : 0xEE);
        }
        CHECK(wrong == 0);   // the positions kept are back where they were, and nothing else was written
        memcpy(mem, want, mem_size);
    }
    free(want);
    free(state), free(back);
    // the app starts again with another model: nothing of the old one is read
    e.idx_hash ^= 0x10;
    engine_conv_sig(&e, "1.21", &sig);
    conv_open(&cv, prefix, 2, 64ull << 20, 0, &sig);
    CHECK(cv.removed == 1 && !cv.slot[0].used);
    for (int s = 0; s < CONV_SLOTS_MAX; s++) conv_drop(&cv, s);
    char use[420];
    snprintf(use, sizeof(use), "%s.use", prefix);
    remove(use);
}

static void test_not_kept(void) {
    lay_out();
    e.kv_kbits = 2;
    CHECK(engine_conv_pos_bytes(&e) == 0 && engine_conv_runs(&e, 0, 10, mark, NULL) == -1);
    lay_out();
    e.kv_kbits = 3, e.kv_vbits = 3;
    CHECK(engine_conv_pos_bytes(&e) == 0);
    lay_out();
    e.win_layers = e.full_mask;
    CHECK(engine_conv_pos_bytes(&e) == 0);
    lay_out();
    e.tq = 0;
    CHECK(engine_conv_pos_bytes(&e) == 0);
    lay_out();
    e.qwen35 = 0;
    CHECK(engine_conv_pos_bytes(&e) == 0);
    lay_out();
    e.tq_split = 0;   // (more than one block, and no place for the second)
    CHECK(engine_conv_pos_bytes(&e) == 0);
    e.max_seq = 8192;   // (the 8K context: one block)
    CHECK(engine_conv_pos_bytes(&e) == N_FULL * N_KV * (HD + 8));
    e.kv_vbits = 5;
    CHECK(engine_conv_pos_bytes(&e) == 0);
}

static void test_sig(void) {
    ConvSig a, b;
    lay_out();
    e.idx_bytes = 70000, e.idx_hash = 0xabcdef, e.weights_size = 5ull << 30;
    engine_conv_sig(&e, "1.21", &a);
    engine_conv_sig(&e, "1.21", &b);
    CHECK(!memcmp(&a, &b, sizeof(a)) && a.format == CONV_FORMAT && a.per_pos == engine_conv_pos_bytes(&e));
    CHECK(a.state_bytes == 5000 && a.block == 8192 && a.state_mode == 32 && !strcmp(a.app, "1.21"));
    engine_conv_sig(&e, "1.22", &b);
    CHECK(memcmp(&a, &b, sizeof(a)));
    e.idx_hash++;
    engine_conv_sig(&e, "1.21", &b);
    CHECK(memcmp(&a, &b, sizeof(a)));
    e.idx_hash--, e.weights_size += 1;
    engine_conv_sig(&e, "1.21", &b);
    CHECK(memcmp(&a, &b, sizeof(a)));
    e.weights_size -= 1, state_size = 5000 + 16384;   // (the MTP head came: its carry is part of the state)
    engine_conv_sig(&e, "1.21", &b);
    CHECK(memcmp(&a, &b, sizeof(a)));
    state_size = 5000, e.full_mask = 1u << 1 | 1u << 4 | 1u << 6;
    engine_conv_sig(&e, "1.21", &b);
    CHECK(memcmp(&a, &b, sizeof(a)));
    e.full_mask = 1u << 1 | 1u << 4 | 1u << 7, e.state16 = 1;
    engine_conv_sig(&e, "1.21", &b);
    CHECK(memcmp(&a, &b, sizeof(a)) && b.state_mode == 16);
    e.state16 = 0;
    engine_conv_sig(&e, "1.21", &b);
    CHECK(!memcmp(&a, &b, sizeof(a)));
}

static void test_27b(void) {
    lay_out_model(1);
    CHECK(engine_conv_pos_bytes(&e) == N_FULL * N_KV * (96 + 4 + 96 + 4));
    range(0, 0);
    range(0, 1);
    range(8191, 2);
    range(0, 16384);

    ConvSig a, b;
    engine_conv_sig(&e, "1.21", &a);
    CHECK(a.state_bytes == 5120 + 8 * 51200 && a.zero);
    e.kv_kbits = 4;
    engine_conv_sig(&e, "1.21", &b);
    CHECK(b.kv_kbits != a.kv_kbits);
    e.kv_kbits = 3, e.kv_vbits = 4;
    engine_conv_sig(&e, "1.21", &b);
    CHECK(b.kv_vbits != a.kv_vbits);
    e.kv_vbits = 3, e.win++;
    engine_conv_sig(&e, "1.21", &b);
    CHECK(b.zero != a.zero);
    e.win--, e.win_ring++;
    engine_conv_sig(&e, "1.21", &b);
    CHECK(b.zero != a.zero);
    e.win_ring--, e.win_layers ^= (1ull << 1) | (1ull << 2);
    engine_conv_sig(&e, "1.21", &b);
    CHECK(a.per_pos == b.per_pos && a.state_bytes == b.state_bytes && b.zero != a.zero);
    e.win_layers ^= (1ull << 1) | (1ull << 2);
    park_size += 256;
    engine_conv_sig(&e, "1.21", &b);
    CHECK(b.state_bytes == a.state_bytes + 256);
    park_size -= 256;
    e.t27 = 0;
    engine_conv_sig(&e, "1.21", &b);
    CHECK(b.state_bytes == state_size && b.zero != a.zero);
}

// A weights file of `size` bytes, each one a function of its place and of `seed`; then byte `flip` (if any) changed
static void weights_file(uint64_t size, uint32_t seed, int64_t flip) {
    FILE* f = fopen(weights, "wb");
    static uint8_t b[65536];
    for (uint64_t at = 0; f && at < size; at += sizeof(b)) {
        for (uint32_t i = 0; i < sizeof(b); i++) b[i] = (uint8_t)(mix(seed, (uint32_t)(at + i)) >> 11);
        if (flip >= (int64_t)at && flip < (int64_t)(at + sizeof(b))) b[flip - (int64_t)at] ^= 0x40;
        fwrite(b, 1, size - at < sizeof(b) ? (size_t)(size - at) : sizeof(b), f);
    }
    if (f) fclose(f);
}

static void test_weights(void) {
    const uint64_t piece = ENGINE_CONV_PIECE, big = 3 * 1024 * 1024 + 12345;   // (longer than all the pieces: 1 MiB)
    const uint64_t step = (big - piece) / (ENGINE_CONV_PIECES - 1);
    int ok = 0;
    weights_file(big, 1, -1);
    uint64_t h = engine_conv_weights_hash(weights, &ok);
    CHECK(ok && h && engine_conv_weights_hash(weights, &ok) == h && ok);
    // a byte of a piece changed: the first, one in the middle, the last of the file
    const int64_t in[] = {0, (int64_t)piece - 1, (int64_t)(7 * step + 100), (int64_t)big - 1, (int64_t)(big - piece)};
    for (unsigned i = 0; i < sizeof(in) / sizeof(in[0]); i++) {
        weights_file(big, 1, in[i]);
        CHECK(engine_conv_weights_hash(weights, &ok) != h && ok);
    }
    weights_file(big, 1, (int64_t)piece);   // a byte between two pieces is not read: the same hash (what a sample is)
    CHECK(engine_conv_weights_hash(weights, &ok) == h && ok);
    weights_file(big, 2, -1);               // other weights of the same length
    CHECK(engine_conv_weights_hash(weights, &ok) != h && ok);
    weights_file(big + 1, 1, -1);           // a byte longer
    CHECK(engine_conv_weights_hash(weights, &ok) != h && ok);
    // short files are read whole: any byte counts, and so does the length
    for (uint64_t size = 1; size <= 1024 * 1024; size = size * 37 + 5) {
        weights_file(size, 3, -1);
        uint64_t s = engine_conv_weights_hash(weights, &ok);
        CHECK(ok);
        weights_file(size, 3, (int64_t)(size / 2));
        CHECK(engine_conv_weights_hash(weights, &ok) != s && ok);
        weights_file(size + 1, 3, -1);
        CHECK(engine_conv_weights_hash(weights, &ok) != s && ok);
    }
    weights_file(1024 * 1024, 3, -1);       // exactly all the pieces
    uint64_t s = engine_conv_weights_hash(weights, &ok);
    weights_file(1024 * 1024, 3, 1024 * 1024 - 1);
    CHECK(engine_conv_weights_hash(weights, &ok) != s && ok);
    // in the signature: other weights of the same size, index and time are another model; no file, nothing is kept
    ConvSig a, b;
    lay_out();
    weights_file(big, 1, -1);
    engine_conv_sig(&e, "1.21", &a);
    CHECK(a.weights_hash == h && a.per_pos == engine_conv_pos_bytes(&e));
    weights_file(big, 1, 0);
    engine_conv_sig(&e, "1.21", &b);
    b.weights_time = a.weights_time;
    CHECK(b.weights_hash != h && memcmp(&a, &b, sizeof(a)));
    b.weights_hash = h;
    CHECK(!memcmp(&a, &b, sizeof(a)));   // (the hash was the only difference)
    remove(weights);
    CHECK(engine_conv_weights_hash(weights, &ok) == 0 && !ok);
    engine_conv_sig(&e, "1.21", &b);
    CHECK(b.per_pos == 0 && b.weights_hash == 0);
    weights_file(0, 1, -1);                 // an empty file is no weights either
    CHECK(engine_conv_weights_hash(weights, &ok) == 0 && !ok);
    weights_file(4096, 1, -1);              // (the other tests: a small one)
}

int main(int argc, char** argv) {
    snprintf(weights, sizeof(weights), "%s/engine_conv_test_weights.bin", argc > 1 ? argv[1] : ".");
    test_weights();
    test_runs();
    test_files(argc > 1 ? argv[1] : ".", 0);
    test_not_kept();
    test_sig();
    test_27b();
    test_files(argc > 1 ? argv[1] : ".", 1);
    remove(weights);
    free(mem), free(seen);
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
