// Host test for chat/mrope.h (Qwen3.5 M-RoPE rows) against tests/vision/mrope_golden.bin (pc/vision_ref.py).
// Build and run (from the repo root):
//   gcc -std=c99 -Wall -Wextra -g -I chat tests/mrope_test.c -lm -o build/mrope_test && build/mrope_test
#include <stdio.h>
#include <stdlib.h>

#include "mrope.h"

#define ROPE_DIM 64
#define THETA 1e7f

static int fails, checks;
#define CHECK(c)                                                              \
    do {                                                                      \
        checks++;                                                             \
        if (!(c)) {                                                           \
            fails++;                                                          \
            fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c); \
        }                                                                     \
    } while (0)

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "tests/vision/mrope_golden.bin";
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    int32_t hd[2];
    if (fread(hd, 4, 2, f) != 2 || hd[0] <= 0 || hd[1] <= 0 || hd[1] > 8) return fprintf(stderr, "bad header\n"), 1;
    int L = hd[0], nim = hd[1];
    MmImage im[8];
    for (int k = 0; k < nim; k++) {
        int32_t m[3];
        if (fread(m, 4, 3, f) != 3) return 1;
        im[k].slot0 = m[0], im[k].lh = m[1], im[k].lw = m[2], im[k].rows = NULL;
    }
    int32_t* pos3 = malloc((size_t)3 * L * 4);
    float* want = malloc((size_t)L * ROPE_DIM * 4);
    if (fread(pos3, 4, (size_t)3 * L, f) != (size_t)3 * L || fread(want, 4, (size_t)L * ROPE_DIM, f) != (size_t)L * ROPE_DIM)
        return fprintf(stderr, "short file\n"), 1;
    fclose(f);

    // positions: exact
    int bad = 0;
    for (int p = 0; p < L; p++) {
        int got[3];
        mrope_pos3(im, nim, p, got);
        for (int a = 0; a < 3; a++) bad += got[a] != pos3[a * L + p];
    }
    CHECK(bad == 0);

    // axis split: 11 t, 11 h, 10 w
    int cnt[3] = {0, 0, 0};
    for (uint32_t i = 0; i < ROPE_DIM / 2; i++) cnt[mrope_axis(i)]++;
    CHECK(cnt[0] == 11 && cnt[1] == 11 && cnt[2] == 10);

    // rows: the plain table as engine.c builds it, then the M-RoPE rows over every slot
    float* table = malloc((size_t)L * ROPE_DIM * 4);
    float* rows = malloc((size_t)L * ROPE_DIM * 4);
    for (int p = 0; p < L; p++)
        for (int i = 0; i < ROPE_DIM / 2; i++) {
            double ang = p * pow((double)THETA, -2.0 * i / ROPE_DIM);
            table[p * ROPE_DIM + i] = (float)cos(ang);
            table[p * ROPE_DIM + ROPE_DIM / 2 + i] = (float)sin(ang);
        }
    mrope_fill(rows, table, ROPE_DIM, THETA, im, nim, 0, L);
    double err = 0;
    for (int k = 0; k < L * ROPE_DIM; k++) err = fmax(err, fabs((double)rows[k] - want[k]));
    printf("rows vs vision_ref: max abs err %.2e over %d slots\n", err, L);
    CHECK(err < 1e-4);   // vision_ref's angles are float32 (positions up to ~260): ~1e-5 of rounding

    // text before the first image is the plain table, bit for bit (text-only runs see no change)
    CHECK(!memcmp(rows, table, (size_t)im[0].slot0 * ROPE_DIM * 4));
    // filling from the middle gives the same rows as filling everything
    float* part = malloc((size_t)L * ROPE_DIM * 4);
    memcpy(part, rows, (size_t)L * ROPE_DIM * 4);
    memset(part + (size_t)100 * ROPE_DIM, 0, (size_t)(L - 100) * ROPE_DIM * 4);
    mrope_fill(part, table, ROPE_DIM, THETA, im, nim, 100, L);
    CHECK(!memcmp(part, rows, (size_t)L * ROPE_DIM * 4));
    // no images: the table itself
    mrope_fill(part, table, ROPE_DIM, THETA, im, 0, 0, L);
    CHECK(!memcmp(part, table, (size_t)L * ROPE_DIM * 4));

    free(pos3), free(want), free(table), free(rows), free(part);
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
