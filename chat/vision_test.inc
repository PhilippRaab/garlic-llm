// Vision start-up test (HANDOFF.md M4 Check B), GARLIC_VISION builds only; included by main.c (it uses eng, say,
// read_all, tok, tok_piece, now). Runs when /data/garlic_vistest.bin exists (written on the PC by
// tests/vision/make_vistest.py): a prompt with one image whose rows were computed on the PC by pc/vision_ref.py,
// and Hugging Face's greedy answer to it. The engine reads the prompt with those rows in place of the
// <|image_pad|> embeddings and the M-RoPE positions, answers greedily, and the log says how many tokens match.
//   "PVT1", u32 n, slot0, lh, lw, hidden, n_expect; u32 ids[n]; u32 expect[n_expect]; f32 rows[lh * lw][hidden]
// With the MTP head loaded the answer is made a second time through engine_spec_step (its drafts after the image
// use the shifted positions too); greedy, so it must be the same tokens.
#define VISTEST_FILE "/data/garlic_vistest.bin"

static int vistest_answer(const uint32_t* ids, int n, int spec, uint32_t* out, int max, double* secs) {
    uint32_t next = 0;
    double t0 = now();
    if (engine_run(&eng, ids, n, 0, 0.0f, 1, &next)) return say("vision test: %s", eng.error), -1;
    int k = 0, p = n;
    out[k++] = next;
    while (k < max) {
        uint32_t t = next;
#ifdef GARLIC_SPEC
        if (spec) {
            uint32_t ex[8];
            int ne = 0;
            if (engine_spec_step(&eng, t, p++, 0.0f, 1, max - k + 1, ex, &ne, &next)) return say("vision test: %s", eng.error), -1;
            for (int j = 0; j < ne && k < max; j++, p++) out[k++] = ex[j];
            if (k < max) out[k++] = next;
            continue;
        }
#else
        (void)spec;
#endif
        if (engine_run(&eng, &t, 1, p++, 0.0f, 1, &next)) return say("vision test: %s", eng.error), -1;
        out[k++] = next;
    }
    *secs = now() - t0;
    return k;
}

static void vision_test(void) {
    size_t sz;
    uint8_t* b = read_all(VISTEST_FILE, &sz);
    if (!b) return;
    uint32_t h[7];
    if (sz < 32 || memcmp(b, "PVT1", 4)) {
        say("vision test: %s is not a PVT1 file", VISTEST_FILE);
        free(b);
        return;
    }
    memcpy(h, b + 4, sizeof(h));
    uint32_t n = h[0], slot0 = h[1], lh = h[2], lw = h[3], hid = h[4], ne = h[5];
    size_t need = 32 + 4ull * n + 4ull * ne + 4ull * lh * lw * hid;
    if (hid != eng.hidden || n == 0 || ne == 0 || ne > 256 || sz < need) {
        say("vision test: bad file (hidden %u, model %u; %zu of %zu bytes)", hid, eng.hidden, sz, need);
        free(b);
        return;
    }
    const uint32_t* ids = (const uint32_t*)(b + 32);
    const uint32_t* expect = ids + n;
    const float* rows = (const float*)(expect + ne);
    uint32_t got[256];
    for (int spec = 0; spec < 2; spec++) {
#ifdef GARLIC_SPEC
        if (spec && !spec_active(&eng)) break;
#else
        if (spec) break;
#endif
        engine_reset(&eng);
        if (engine_image(&eng, (int)slot0, (int)lh, (int)lw, rows)) {
            say("vision test: %s", eng.error);
            break;
        }
        double secs = 0;
        int k = vistest_answer(ids, (int)n, spec, got, (int)ne, &secs);
        if (k < 0) break;
        int same = 0;
        while (same < k && got[same] == expect[same]) same++;
        char ans[1024];
        int al = 0;
        for (int i = 0; i < k; i++) {
            const uint8_t* piece;
            int nb = tok_piece(&tok, got[i], &piece);
            if (al + nb < (int)sizeof(ans) - 1) memcpy(ans + al, piece, nb), al += nb;
        }
        ans[al] = 0;
        say("vision test%s: %d of %d tokens as Hugging Face (first difference at %d), prompt %u tokens with %ux%u image "
            "tokens at %u, %.1f s: %s", spec ? " (MTP)" : "", same, k, same < k ? same : -1, n, lh, lw, slot0, secs, ans);
    }
    engine_reset(&eng);
    free(b);
}
