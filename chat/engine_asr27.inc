// The 27B's dictation on demand (chat/asr_lend.h has the arithmetic). The whole model fills its two blocks, so
// Parakeet or Nemotron (339 MiB of weights, 52 of work memory) is loaded when the user starts to dictate, into memory
// of the engine's block that the model lends for the moment, and what was lent is put back when the text is there:
//   - the context cache's blocks past the conversation and below the kept states: nothing to put back;
//   - the block's free tail and, right before it, the MTP head's memory: its weights are read again and it follows
//     the conversation from the model's next run on (asr27_head_back);
//   - the largest matrices at the start of the weights, as many as it still takes: read again from the weights file,
//     the same bytes in the same place.
// Nothing of the second block is lent. The dictation's kernels (kernels_asr.bin, pc/export_kernels_asr.py) are loaded
// with it, into its work memory. While memory is lent the model does not run (asr27_gate, engine.c).

#define A27_MARGIN (1ull << 20)   // of the block's tail, left alone (as spec27_setup leaves it)

static double a27_now(const Engine* e) { return (double)sceKernelReadTsc() / e->tsc_freq; }

int asr27_busy(const Engine* e) { return e->a27_state; }

// What was lent, read again from the weights file in the file's order: the matrices and, if its memory went too, the
// head's weights that lie in the engine's block. 0, or -1; *bytes: how much was read.
static int a27_reread(Engine* e, uint64_t* bytes) {
    uint32_t list[32], n = 0;
    uint64_t lo = (uint64_t)(uintptr_t)e->mem, hi = lo + e->mem_size;
    for (int i = 0; i < e->a27_n; i++) list[n++] = e->a27_lent[i];
    for (uint32_t i = 0; e->a27_head && i < e->mtp_recs && n < 32; i++) {
        uint32_t k = e->n_tensors + e->ext_recs + i;
        if (e->t[k].gpu >= lo && e->t[k].gpu < hi) list[n++] = k;
    }
    for (uint32_t a = 1; a < n; a++)
        for (uint32_t b = a; b > 0 && e->t[list[b - 1]].off > e->t[list[b]].off; b--) {
            uint32_t x = list[b];
            list[b] = list[b - 1], list[b - 1] = x;
        }
    *bytes = 0;
    int f = open(e->weights_path, O_RDONLY);
    if (f < 0) return -1;
    int ok = 1;
    for (uint32_t k = 0; ok && k < n; k++) {
        const Tensor* t = &e->t[list[k]];
        for (uint64_t d = 0; ok && d < t->size;) {
            uint64_t c = t->size - d < (32ull << 20) ? t->size - d : (32ull << 20);
            ok = view_pread(f, (uint8_t*)(uintptr_t)t->gpu + d, c, t->off + d) == (long long)c;
            if (ok) d += c, *bytes += c;
        }
    }
    close(f);
    return ok ? 0 : -1;
}

int asr27_return(Engine* e) {
    Asr* a = &e->asr;
    e->a27_cancel = 0;
    if (!e->a27_state) return 0;
    double t0 = a27_now(e);
    a->ready = 0;
    if (e->a27_nk) e->nk = e->a27_nk, e->a27_nk = 0;   // (the dictation's kernels go with its memory)
    asr_free(a);
    memset(a, 0, sizeof(*a));
    e->a27_state = 2;
    uint64_t bytes = 0;
    int r = -1;
    for (int tries = 0; r && tries < 3; tries++) r = a27_reread(e, &bytes);
    if (r) {
        e->a27_state = 3;
        fail(e, "the model's weights could not be read back after the dictation: close the app and open it again");
        say("27B: %s", e->error);
        return -1;
    }
    __asm__ volatile("sfence" ::: "memory");
    double dt = a27_now(e) - t0;
    say("27B: %d matrices%s (%u MiB) read back in %.2f s (%.0f MiB/s) after the dictation", e->a27_n,
        e->a27_head ? " and the MTP head's weights" : "", (unsigned)(bytes >> 20), dt,
        dt > 0 ? (double)bytes / 1048576.0 / dt : 0.0);
    e->a27_n = 0;   // (a27_head stays: the head is switched on again by the model's next run, asr27_head_back)
    e->a27_state = 0;
    return 0;
}

// The MTP head after a dictation that had its memory: on again from position pos, the first one the model writes
// after it. engine_run calls it, in the thread the model runs in: the head's state is that thread's alone, and main.c
// may have told the head where to follow from (spec_follow) while its weights were still being read.
static void asr27_head_back(Engine* e, int pos) {
    if (!e->a27_head || e->a27_state) return;
    e->a27_head = 0;
    spec27_resume(e, pos);
}

int asr27_load(Engine* e, const char* dir, int model, int prompt) {
    Asr* a = &e->asr;
    double t0 = a27_now(e);
    if (!e->t27 || !e->whole || !e->blk2 || !e->tq_split || !e->kv_all) {
        fail(e, "dictation on demand: only with the whole model in its two blocks");
        return -1;
    }
    if (e->a27_state || a->ready) {
        fail(e, "dictation on demand: the memory is already lent");
        return -1;
    }
    // the dictation's kernels, and its index and vocabulary: nothing is lent before all of it is known to be there
    char path[256];
    size_t ksize = 0;
    snprintf(path, sizeof(path), "%s/kernels_asr.bin", dir);
    uint8_t* kd = read_file(path, &ksize);
    uint32_t kn = 0, ktext = 0;
    if (kd && ksize >= 12 && !memcmp(kd, "PKRN", 4)) memcpy(&kn, kd + 4, 4), memcpy(&ktext, kd + 8, 4);
    if (!kn || ksize < 12 + (uint64_t)kn * 52 + ktext || e->nk + (int)kn > (int)(sizeof(e->k) / sizeof(e->k[0]))) {
        free(kd);
        fail(e, "dictation on demand: cannot read %s", path);
        return -1;
    }
    if (asr_open(e, dir, model, prompt)) {
        free(kd);
        fail(e, "dictation on demand: the dictation model's files are not there");
        return -1;
    }
    a->max_frames = ASR27_FRAMES;
    uint64_t ktext_al = (ktext + 255) & ~255ull;
    uint64_t work = ktext_al + (256u << 10) + (uint64_t)ASR27_FRAMES * 143360 + (64u << 10);

    // the dictation's tensors in the file's order, and the model's with where each lies
    uint32_t nt = a->nt, m = e->n_tensors + e->ext_recs;
    uint64_t* to = malloc((size_t)nt * 16 + 16);
    uint64_t* ma = malloc((size_t)m * 16 + 16);
    LendPlan pl;
    int planned = -1, head = 0, pin_lent = 0;
    if (to && ma) {
        uint64_t *te = to + nt, *ms = ma + m, hlo = 0;
        for (uint32_t i = 0; i < nt; i++) {   // (insertion sort by offset: the index is in the file's order already)
            uint32_t j = i;
            for (; j > 0 && to[j - 1] > a->t[i].off; j--) to[j] = to[j - 1], te[j] = te[j - 1];
            to[j] = a->t[i].off, te[j] = a->t[i].off + a->t[i].size;
        }
        for (uint32_t i = 1; i < nt; i++)   // (a record inside another one's bytes ends where that one ends)
            if (te[i] < te[i - 1]) te[i] = te[i - 1];
        for (uint32_t i = 0; i < m; i++) ma[i] = e->t[i].gpu, ms[i] = e->t[i].size;
        // what the cache still stands for: the conversation (where its last write ended) and the kept states
        int keep = e->kv_high > e->snap_n ? e->kv_high : e->snap_n;
        if (e->park_n > keep) keep = e->park_n;
        if (e->pin_n > keep) keep = e->pin_n;
        head = spec27_lendable(e, &hlo);
        LendState st = {(uint64_t)(uintptr_t)e->mem, gpu_limit(e), e->next, e->kv_all, e->tq_split, e->max_seq / 8192,
                        (uint32_t)keep, e->snap_n ? e->snap_floor : 0, e->park_n ? e->park_floor : 0, head, hlo,
                        A27_MARGIN};
        planned = lend_plan(&st, ma, ms, (int)m, to, te, (int)nt, work, &pl);
        if (planned && st.size < e->mem_size) {
            st.size = e->mem_size;
            planned = lend_plan(&st, ma, ms, (int)m, to, te, (int)nt, work, &pl);
            pin_lent = !planned;
        }
    }
    free(to), free(ma);
    if (planned) {
        free(kd);
        asr_free(a);
        memset(a, 0, sizeof(*a));
        fail(e, "dictation on demand: no room for the dictation model");
        return -1;
    }
    int k = pl.k, np = pl.np, nfree = pl.nh - (pl.k > 0);
    uint64_t work_at = pl.work_at;
    memcpy(a->part, pl.part, sizeof(a->part));

    // from here on memory is lent: any way out goes through asr27_return
    e->a27_n = k;
    for (int i = 0; i < k; i++) e->a27_lent[i] = (uint32_t)pl.run[i];
    e->a27_head = head;
    e->a27_state = 1;
    if (pin_lent || head) engine_pin_drop(e);   // the buffer or the head's KV for the prefix was lent
    if (head) spec27_suspend();
    uint64_t lent = 0;
    for (int h = 0; h < pl.nh; h++) lent += pl.hole[h].size;
    say("asr: on demand, %u MiB lent (%d holes that were free%s, %d matrices of %u MiB) for %d parts and %u MiB of "
        "work memory",
        (unsigned)(lent >> 20), nfree, head ? " or the MTP head's" : "", k,
        (unsigned)(k ? e->t[pl.run[0]].size >> 20 : 0), np, (unsigned)(work >> 20));

    memcpy((void*)(uintptr_t)work_at, kd + 12 + kn * 52, ktext);
    __asm__ volatile("sfence" ::: "memory");
    int nk1 = e->nk;
    for (uint32_t i = 0; i < kn; i++) {   // (as load_kernels; the ones the model's set has under the same name stay)
        const uint8_t* r = kd + 12 + i * 52;
        GpuKernel* g = &e->k[nk1];
        memcpy(g->name, r, 32);
        g->name[31] = 0;
        int have = 0;
        for (int j = 0; j < e->nk && !have; j++) have = !strcmp(e->k[j].name, g->name);
        if (have) continue;
        nk1++;
        uint32_t entry;
        memcpy(&entry, r + 32, 4);
        memcpy(&g->rsrc1, r + 36, 4);
        memcpy(&g->rsrc2, r + 40, 4);
        memcpy(&g->user_sgprs, r + 44, 4);
        memcpy(&g->kernarg_sgpr, r + 48, 4);
        g->addr = work_at + entry;
    }
    e->a27_nk = e->nk;
    e->nk = nk1;
    free(kd);

    a->n_part = np;
    a->model = a->part[0].addr;
    double t1 = a27_now(e);
    uint64_t end = 0;
    int r = asr_read(a, &e->a27_cancel);
    double t2 = a27_now(e);
    if (!r) r = asr_work(e, work_at + ktext_al, work_at + work, &end);
    if (r) {
        int stopped = e->a27_cancel;
        asr27_return(e);
        fail(e, stopped ? "dictation on demand: stopped" : "dictation on demand: the dictation model could not be loaded");
        say("asr: %s", e->error);
        return -1;
    }
    __asm__ volatile("sfence" ::: "memory");
    a->ready = 1;
    say("asr: %s weights %u MiB read into %d parts in %.2f s (%.0f MiB/s); ready %.2f s after the button",
        a->kind == ASR_NEMOTRON ? "Nemotron" : "Parakeet", (unsigned)(a->size >> 20), np, t2 - t1,
        t2 > t1 ? (double)a->size / 1048576.0 / (t2 - t1) : 0.0, a27_now(e) - t0);
    return 0;
}
