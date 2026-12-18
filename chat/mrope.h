// Qwen3.5 M-RoPE (text positions with images), as rows of the engine's RoPE table. Header only, no console calls:
// chat/engine.c includes it and tests/mrope_test.c checks it on the PC against pc/vision_ref.py (itself checked
// against Hugging Face's get_rope_index, HANDOFF.md M1 Check B).
//
// Each token of the KV cache (a "slot") gets a 3D position (t, h, w):
//   text      t = h = w = slot + delta, delta = the shift left by the images before it (0 without images)
//   image     tokens of a merged lh x lw grid, row-major from slot0: (s, s + row, s + col), s = slot0 + delta
//   after it  text resumes at s + max(lh, lw), so delta grows by max(lh, lw) - lh * lw (<= 0)
// <|vision_start|> / <|vision_end|> are text. Rope pair i (of rope_dim / 2 = 32) takes its angle from axis
// H if i % 3 == 1 and i < 33, W if i % 3 == 2 and i < 30, T otherwise (mrope_section [11, 11, 10], interleaved).
// A row is [cos of the pairs][sin of the pairs], the layout of shaders/attn.h's rope table, so with all three axes
// equal it is that table's row (slot + delta): text rows are copied from it.
#ifndef CHAT_MROPE_H
#define CHAT_MROPE_H

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int slot0;                  // KV slot of the image's first <|image_pad|>
    int lh, lw;                 // merged grid (patch grid / 2): lh * lw tokens
    const float* rows;          // its embedding rows [lh * lw][hidden] until the run that writes them (engine.c)
} MmImage;

static inline int mrope_tokens(const MmImage* m) { return m->lh * m->lw; }

// Axis of rope pair i: 0 = t, 1 = h, 2 = w.
static inline int mrope_axis(uint32_t i) {
    if (i % 3 == 1 && i < 33) return 1;
    if (i % 3 == 2 && i < 30) return 2;
    return 0;
}

// The 3D position of KV slot `slot` (images sorted by slot0, not overlapping).
static inline void mrope_pos3(const MmImage* im, int nim, int slot, int out[3]) {
    int delta = 0;
    for (int k = 0; k < nim; k++) {
        int n = mrope_tokens(&im[k]);
        if (slot < im[k].slot0) break;
        if (slot < im[k].slot0 + n) {
            int r = (slot - im[k].slot0) / im[k].lw, c = (slot - im[k].slot0) % im[k].lw, s = im[k].slot0 + delta;
            out[0] = s, out[1] = s + r, out[2] = s + c;
            return;
        }
        delta += (im[k].lh > im[k].lw ? im[k].lh : im[k].lw) - n;
    }
    out[0] = out[1] = out[2] = slot + delta;
}

// Rows [from, to) of the M-RoPE table `rows` ([slot][rope_dim]). table: the plain RoPE table (row p = position p),
// for the text rows. Image rows are computed as the table is (double, angle = position * theta^(-2 i / rope_dim)).
static inline void mrope_fill(float* rows, const float* table, uint32_t rope_dim, float theta, const MmImage* im,
                              int nim, int from, int to) {
    uint32_t half = rope_dim / 2;
    for (int p = from; p < to; p++) {
        int pos[3];
        mrope_pos3(im, nim, p, pos);
        float* row = rows + (uint64_t)p * rope_dim;
        if (pos[0] == pos[1] && pos[1] == pos[2]) {
            memcpy(row, table + (uint64_t)pos[0] * rope_dim, rope_dim * sizeof(float));
            continue;
        }
        for (uint32_t i = 0; i < half; i++) {
            double ang = pos[mrope_axis(i)] * pow((double)theta, -2.0 * i / rope_dim);
            row[i] = (float)cos(ang);
            row[half + i] = (float)sin(ang);
        }
    }
}

#endif
