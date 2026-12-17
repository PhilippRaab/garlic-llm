// The 9B's resident embedding rows (engine.h rowtab; with a second block of GPU memory). Included by engine.c, and by
// tests/ext9_test.c with stubs for what engine.c gives it (say, read_file).
// The input embedding stays in the weights file (cpu_embed): a token's row is read from the disk the first time it
// comes up, 17 ms each on the console's hard disk. With the room the second block frees, a table in the engine's
// block holds the rows of the tokens most used:
//  - slots 0 .. row_nd - 1: the MTP head's draft rows, lm_head's first rows. They are the head's own table, which
//    lived in T3's lent memory (engine_spec.inc); spec_load reads it here once instead (row_nd_ok);
//  - the next row_nx slots: the tokens assets/rows_extra.bin lists (pc/rows_extra_9b.py), read from the embedding at
//    start-up in one pass over it.
// A row is the file's bytes as they are (q4row), so what the engine works out from a resident row is what it works
// out from the disk's. row_slot[token] is the token's slot (16 bits, 0xFFFF: none, so 65535 slots at most).

// The table's shape from the assets: mtp.idx's draft rows and rows_extra.bin's list. Nothing (no table) when neither
// is there or the embedding is not in q4row.
static __attribute__((unused)) void rows_setup(Engine* e, const char* dir) {
    char p[256];
    size_t sz;
    const Tensor* t0 = &e->t[0];
    e->row_nd = e->row_nx = 0;
    if (t0->fmt != 4 || t0->cols % 32) return;
    uint64_t rb = t0->cols / 2 + t0->cols / 16;
    snprintf(p, sizeof(p), "%s/mtp.idx", dir);
    uint8_t* d = read_file(p, &sz);
    if (d && sz >= 152 && !memcmp(d, "PMTP", 4)) {   // (engine_spec.inc spec_init: nd, then the table's bytes)
        uint32_t nd;
        uint64_t tsize;
        memcpy(&nd, d + 4, 4);
        memcpy(&tsize, d + 144, 8);
        if (nd && nd < 65535 && nd <= e->vocab && tsize == nd * rb) e->row_nd = nd;
    }
    free(d);
    snprintf(p, sizeof(p), "%s/rows_extra.bin", dir);
    d = read_file(p, &sz);
    if (d && sz >= 8 && !memcmp(d, "PROW", 4)) {
        uint32_t n;
        memcpy(&n, d + 4, 4);
        int ok = n && (sz - 8) / 4 >= n;
        for (uint32_t i = 0; ok && i < n; i++) {   // (ascending token ids, each a row of the embedding)
            uint32_t a, b = 0;
            memcpy(&a, d + 8 + (size_t)i * 4, 4);
            if (i) memcpy(&b, d + 8 + (size_t)(i - 1) * 4, 4);
            ok = a < t0->rows && (!i || a > b);
        }
        if (ok && e->row_nd + n > 65535) n = 65535 - e->row_nd;   // (the last slot number means "none")
        e->row_extra = ok ? malloc((size_t)n * 4) : NULL;
        if (e->row_extra) {
            memcpy(e->row_extra, d + 8, (size_t)n * 4);
            e->row_nx = n;
        }
    }
    free(d);
    e->row_slot = e->row_nd + e->row_nx ? malloc((size_t)t0->rows * 2) : NULL;
    if (!e->row_slot) {
        free(e->row_extra);
        e->row_extra = NULL;
        e->row_nd = e->row_nx = 0;
        return;
    }
    memset(e->row_slot, 0xFF, (size_t)t0->rows * 2);
    for (uint32_t i = 0; i < e->row_nx; i++) e->row_slot[e->row_extra[i]] = (uint16_t)(e->row_nd + i);
}

// No table after all (the layout had no room for it)
static __attribute__((unused)) void rows_drop(Engine* e) {
    free(e->row_slot), free(e->row_extra);
    e->row_slot = NULL, e->row_extra = NULL;
    e->row_nd = e->row_nx = 0, e->row_nd_ok = 0, e->rowtab = 0;
}

// Fit the resident table into `max_rows` slots (dropping draft slots if keep_nd == 0), updating row_slot.
static __attribute__((unused)) void rows_fit(Engine* e, int keep_nd, uint32_t max_rows) {
    if (!e->row_slot) return;
    uint32_t nd = keep_nd ? e->row_nd : 0;
    if (max_rows <= nd) {
        rows_drop(e);
        return;
    }
    uint32_t nx = max_rows - nd;
    if (nx > e->row_nx) nx = e->row_nx;
    for (uint32_t i = nx; i < e->row_nx; i++) e->row_slot[e->row_extra[i]] = 0xFFFF;
    if (!keep_nd && e->row_nd) {
        for (uint32_t i = 0; i < nx; i++) e->row_slot[e->row_extra[i]] = (uint16_t)i;
        e->row_nd = 0;
    }
    e->row_nx = nx;
}

// The table's slot of a token's row, -1 when the row is not there (or not read yet)
static __attribute__((unused)) int32_t rows_slot(const Engine* e, uint32_t tok) {
    if (!e->rowtab || !e->row_slot || tok >= e->t[0].rows) return -1;
    uint32_t s = e->row_slot[tok];
    if (s == 0xFFFF || (s < e->row_nd && !e->row_nd_ok)) return -1;
    return (int32_t)s;
}

// After the weights and the ids: the draft rows' slots (lm_head's row r is slot r), and the extra rows from the
// embedding, in the file's order, 4 MiB of it at a time (e->fd is the weights file). Rows that cannot be read stay
// on the disk, as without the table.
static __attribute__((unused)) void rows_load(Engine* e, ProgressFn progress, void* user) {
    const Tensor* t0 = &e->t[0];
    uint64_t rb = t0->cols / 2 + t0->cols / 16, end = (uint64_t)t0->rows * rb;
    for (uint32_t r = 0; e->ids && r < e->row_nd && r < e->vocab; r++)
        if (e->ids[r] < t0->rows) e->row_slot[e->ids[r]] = (uint16_t)r;
    if (!e->row_nx) return;
    uint64_t cap = 4ull << 20, w0 = 0, wn = 0;
    uint8_t* buf = malloc((size_t)cap);
    uint8_t* dst = (uint8_t*)(uintptr_t)(e->rowtab + (uint64_t)e->row_nd * rb);
    int ok = buf != NULL;
    for (uint32_t i = 0; ok && i < e->row_nx; i++) {
        uint64_t at = (uint64_t)e->row_extra[i] * rb;
        if (at < w0 || at + rb > w0 + wn) {
            w0 = at, wn = end - at < cap ? end - at : cap;
            ok = view_pread(e->fd, buf, wn, t0->off + w0) == (long long)wn;
            if (ok && progress)
                progress(user, (float)(e->weights_size + w0) / (float)(e->weights_size + end), "Cargando el modelo");
        }
        if (ok) memcpy(dst + (uint64_t)i * rb, buf + (at - w0), (size_t)rb);
    }
    free(buf);
    if (!ok) {
        for (uint32_t i = 0; i < e->row_nx; i++)
            if (e->row_slot[e->row_extra[i]] >= e->row_nd) e->row_slot[e->row_extra[i]] = 0xFFFF;
        say("embedding rows: the extra rows could not be read; they stay on the disk");
    } else
        say("embedding rows: %u extra rows read into GPU memory (after the %u draft rows)", e->row_nx, e->row_nd);
#if defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("sfence" ::: "memory");
#endif
}
