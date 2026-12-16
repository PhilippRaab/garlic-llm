// The engine's side of the conversation on the disk (conv_disk.h; engine.c includes this, tests/engine_conv_test.c
// too): which memory holds the attention cache of a range of positions, and what names the model and the cache a
// kept conversation was made with.
//
// The 3- and 4-bit TurboQuant cache in blocks of 8192 positions (shaders/attn_tq.h, shaders/attn_long.h).
// Per non-windowed full layer and block, as engine_init lays it out:
//   k   words  [n_kv][head_dim * kbits / 32][8192] uint   one row of 8192 positions per kv head and word
//       scales [n_kv][8192] float                one row per kv head, right after the words
//   v   codes  [8192][n_kv][head_dim * vbits / 8] bytes  by position
//       scales [8192][n_kv] float                by position, right after the codes
// The block of positions 8192 b.. is b * tq_split bytes further. A range of positions is therefore, per layer,
// n_kv * (head_dim * kbits / 32 + 1) short runs of k and two runs of v. Windowed layers' rings are part of the park.
#include <fcntl.h>
#include <unistd.h>

uint32_t engine_conv_pos_bytes(const Engine* e) {
    if (!e->qwen35 || !e->tq || (e->kv_kbits != 3 && e->kv_kbits != 4) || (e->kv_vbits != 3 && e->kv_vbits != 4) ||
        e->head_dim * e->kv_kbits % 32 || e->head_dim * e->kv_vbits % 8)
        return 0;
    if (e->max_seq > 8192 && !e->tq_split) return 0;
    uint32_t n_full = 0;
    uint64_t full = e->full_mask & ~e->win_layers;
    for (uint32_t i = 0; i < e->n_layers; i++) n_full += full >> i & 1;
    return n_full * e->n_kv * (e->head_dim * (e->kv_kbits + e->kv_vbits) / 8 + 8);
}

int engine_conv_runs(void* engine, uint32_t pos0, uint32_t n, ConvRunFn run, void* io) {
    const Engine* e = engine;
    if (!engine_conv_pos_bytes(e) || (uint64_t)pos0 + n > e->max_seq) return -1;
    const uint64_t rows = (uint64_t)e->n_kv * (e->head_dim * e->kv_kbits / 32 + 1);
    const uint64_t vrow = (uint64_t)e->n_kv * (e->head_dim * e->kv_vbits / 8);
    const uint64_t full = e->full_mask & ~e->win_layers;
    while (n) {
        uint32_t b = pos0 / 8192, p = pos0 % 8192, k = 8192 - p < n ? 8192 - p : n;
        for (uint32_t i = 0; i < e->n_layers; i++) {
            if (!(full >> i & 1)) continue;
            uint8_t* kc = (uint8_t*)(uintptr_t)(e->kc[i] + (uint64_t)b * e->tq_split);
            uint8_t* vc = (uint8_t*)(uintptr_t)(e->vc[i] + (uint64_t)b * e->tq_split);
            for (uint64_t r = 0; r < rows; r++)
                if (run(io, kc + (r * 8192 + p) * 4, (uint64_t)k * 4)) return -1;
            if (run(io, vc + p * vrow, k * vrow)) return -1;
            if (run(io, vc + 8192 * vrow + (uint64_t)p * e->n_kv * 4, (uint64_t)k * e->n_kv * 4)) return -1;
        }
        pos0 += k, n -= k;
    }
    return 0;
}

// A hash of the weights file's length and of pieces of it taken all along the file (ENGINE_CONV_PIECES of them, 1 MiB
// read in all; a file no longer than that, whole). Weights trained again have the same model.idx and the same size as
// the ones they replace, and a copy may carry the same time: only their bytes tell them apart. The file's path too:
// a model of the models folder is another model whatever its bytes. *ok = 0 (and 0) when the file cannot be read.
#define ENGINE_CONV_PIECES 32
#define ENGINE_CONV_PIECE (32u << 10)
static uint64_t engine_conv_weights_hash(const char* path, int* ok) {
#ifdef _WIN32
    int f = open(path, O_RDONLY | O_BINARY);
#define ENGINE_CONV_SEEK _lseeki64
#else
    int f = open(path, O_RDONLY);
#define ENGINE_CONV_SEEK lseek
#endif
    uint8_t* buf = malloc(ENGINE_CONV_PIECE);
    int64_t size = f < 0 ? -1 : (int64_t)ENGINE_CONV_SEEK(f, 0, SEEK_END);
    uint64_t h = 0xcbf29ce484222325ull;
    *ok = buf && size > 0;
    for (int i = 0; i < 8 && *ok; i++) h = (h ^ (uint8_t)((uint64_t)size >> (8 * i))) * 0x100000001b3ull;
    const int64_t whole = (int64_t)ENGINE_CONV_PIECES * ENGINE_CONV_PIECE;
    for (int i = 0; i < ENGINE_CONV_PIECES && *ok; i++) {
        // (a long file: the pieces evenly from its first byte to its last; a short one: one after another)
        int64_t off = size <= whole ? (int64_t)i * ENGINE_CONV_PIECE
                      : i == ENGINE_CONV_PIECES - 1 ? size - ENGINE_CONV_PIECE
                      : (size - ENGINE_CONV_PIECE) / (ENGINE_CONV_PIECES - 1) * i;
        if (off >= size) break;
        int64_t n = size - off < ENGINE_CONV_PIECE ? size - off : ENGINE_CONV_PIECE, got = 0;
        *ok = ENGINE_CONV_SEEK(f, off, SEEK_SET) == off;
        while (*ok && got < n) {
            int k = (int)read(f, buf + got, (size_t)(n - got));
            if (k <= 0) *ok = 0;
            else got += k;
        }
        for (int64_t j = 0; j < got && *ok; j++) h = (h ^ buf[j]) * 0x100000001b3ull;
    }
#undef ENGINE_CONV_SEEK
    if (f >= 0) close(f);
    free(buf);
    for (const char* c = path; *c; c++) h = (h ^ (uint8_t)*c) * 0x100000001b3ull;
    return *ok ? h : 0;
}

// What a conversation kept now is made with: the model (model.idx's size and hash; the weights file's size and hash
// of pieces and of its path), the cache's shape, the size of the state as it is copied now (with the MTP head's
// carry or without, and the rings on 27B), and the app's version. conv_disk.c compares it whole. With weights that
// cannot be read to tell them from others, per_pos is 0: nothing is kept or read back. The weights file's time stays 0: the
// console's stat() does not give it (its struct is laid out otherwise than the toolchain's headers say).
void engine_conv_sig(const Engine* e, const char* app, ConvSig* sig) {
    int ok;
    memset(sig, 0, sizeof(*sig));
    sig->format = CONV_FORMAT;
    sig->per_pos = engine_conv_pos_bytes(e);
    sig->state_bytes = (uint32_t)(e->t27 ? engine_park_bytes(e) : engine_state_size(e));
    sig->idx_bytes = e->idx_bytes, sig->idx_hash = e->idx_hash;
    sig->kv_kbits = e->kv_kbits, sig->kv_vbits = e->kv_vbits, sig->n_kv = e->n_kv, sig->head_dim = e->head_dim;
    sig->n_layers = e->n_layers, sig->block = 8192, sig->state_mode = e->state8 ? 8 : e->state16 ? 16 : 32;
    sig->full_mask = e->full_mask;
    if (e->t27 || e->win || e->win_ring || e->win_layers) {
        uint32_t h = 2166136261u;
        const uint32_t layout[] = {e->t27 != 0, e->win, e->win_ring, (uint32_t)e->win_layers,
                                   (uint32_t)(e->win_layers >> 32)};
        for (unsigned i = 0; i < sizeof(layout) / sizeof(*layout); i++)
            for (unsigned j = 0; j < 4; j++) h = (h ^ (uint8_t)(layout[i] >> (8 * j))) * 16777619u;
        sig->zero = h ? h : 1;
    }
    sig->weights_bytes = e->weights_size;
    sig->weights_hash = engine_conv_weights_hash(e->weights_path, &ok);
    if (!ok) sig->per_pos = 0;
    snprintf(sig->app, sizeof(sig->app), "%s", app ? app : "");
}
