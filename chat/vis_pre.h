// Image decoding and Qwen3.5 / Ornith-1.5 vision preprocessing (pure C, host-testable).
// Matches pc/vision_ref.py:
//   - smart_resize to multiples of 32 (patch=16 * merge=2), pixels in [min_pixels, max_pixels]
//   - separable Catmull-Rom (a = -0.5) bicubic resize with PIL-style support scaling for downsampling
//   - normalize uint8 RGB -> [-1, 1]: (x / 255.0 - 0.5) / 0.5 = x / 127.5 - 1.0
//   - patchify in 2x2-merge-block order, temporal_patch_size=2 (still image duplicated)
//   - bilinear align_corners=True position-embedding indices/weights for 48x48 table
//   - 2D axial RoPE cos/sin tables [N, head_dim/2] (theta = 10000.0)

#ifndef VIS_PRE_H
#define VIS_PRE_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define VIS_MIN_PIXELS 65536
#define VIS_CAP_PIXELS (448 * 448)   // 200,704 -> at most 784 patches = 196 image tokens (up to 1024 patches supported)
#define VIS_MAX_PATCHES 1024         // 256 visual tokens max (e.g. 512x512)

static int vis_round_py(double x) {
    // Python round() ties-to-even; for integer multiples of 32, standard nearbyint matches closely.
    double f = floor(x);
    double d = x - f;
    if (d > 0.5) return (int)f + 1;
    if (d < 0.5) return (int)f;
    int fi = (int)f;
    return (fi & 1) ? fi + 1 : fi;
}

static int vis_smart_resize(int h, int w, int factor, int min_pixels, int max_pixels, int* out_h, int* out_w) {
    if (h <= 0 || w <= 0 || factor <= 0) return -1;
    int mn = h < w ? h : w, mx = h > w ? h : w;
    if ((double)mx / (double)mn > 200.0) return -1;
    int hb = vis_round_py((double)h / factor) * factor;
    int wb = vis_round_py((double)w / factor) * factor;
    if (hb < factor) hb = factor;
    if (wb < factor) wb = factor;
    if ((long long)hb * wb > max_pixels) {
        double beta = sqrt((double)h * (double)w / (double)max_pixels);
        hb = (int)floor((double)h / beta / factor) * factor;
        wb = (int)floor((double)w / beta / factor) * factor;
        if (hb < factor) hb = factor;
        if (wb < factor) wb = factor;
    } else if ((long long)hb * wb < min_pixels) {
        double beta = sqrt((double)min_pixels / ((double)h * (double)w));
        hb = (int)ceil((double)h * beta / factor) * factor;
        wb = (int)ceil((double)w * beta / factor) * factor;
    }
    *out_h = hb;
    *out_w = wb;
    return 0;
}

// PIL bicubic filter (Catmull-Rom, a = -0.5).
static float vis_cubic_w(float x) {
    x = x < 0.0f ? -x : x;
    if (x < 1.0f) return ((1.5f * x - 2.5f) * x) * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

// Separable bicubic resize of uint8 RGB [src_h, src_w, 3] -> uint8 RGB [dst_h, dst_w, 3], matching PIL BICUBIC.
static int vis_resize_bicubic_rgb(const uint8_t* src, int src_h, int src_w, uint8_t* dst, int dst_h, int dst_w) {
    if (src_h == dst_h && src_w == dst_w) {
        memcpy(dst, src, (size_t)src_h * src_w * 3);
        return 0;
    }
    float* tmp = (float*)malloc((size_t)src_h * dst_w * 3 * sizeof(float));
    if (!tmp) return -1;

    // Horizontal pass: [src_h, src_w, 3] -> tmp [src_h, dst_w, 3]
    float xscale = (float)src_w / (float)dst_w;
    float xsupp = xscale > 1.0f ? 2.0f * xscale : 2.0f;
    float xinv = xscale > 1.0f ? 1.0f / xscale : 1.0f;
    int xmax_k = (int)ceilf(xsupp) * 2 + 2;
    float* xw = (float*)malloc((size_t)xmax_k * sizeof(float));
    if (!xw) {
        free(tmp);
        return -1;
    }
    for (int dx = 0; dx < dst_w; dx++) {
        float center = ((float)dx + 0.5f) * xscale;
        int xmin = (int)(center - xsupp + 0.5f);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + xsupp + 0.5f);
        if (xmax > src_w) xmax = src_w;
        int k = xmax - xmin;
        float wsum = 0.0f;
        for (int i = 0; i < k; i++) {
            float w = vis_cubic_w(((float)(xmin + i) + 0.5f - center) * xinv);
            xw[i] = w;
            wsum += w;
        }
        float inv_w = wsum != 0.0f ? 1.0f / wsum : 0.0f;
        for (int i = 0; i < k; i++) xw[i] *= inv_w;
        for (int sy = 0; sy < src_h; sy++) {
            const uint8_t* srow = src + ((size_t)sy * src_w + xmin) * 3;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int i = 0; i < k; i++) {
                float w = xw[i];
                r += w * (float)srow[i * 3 + 0];
                g += w * (float)srow[i * 3 + 1];
                b += w * (float)srow[i * 3 + 2];
            }
            float* d = tmp + ((size_t)sy * dst_w + dx) * 3;
            d[0] = r;
            d[1] = g;
            d[2] = b;
        }
    }
    free(xw);

    // Vertical pass: tmp [src_h, dst_w, 3] -> dst [dst_h, dst_w, 3]
    float yscale = (float)src_h / (float)dst_h;
    float ysupp = yscale > 1.0f ? 2.0f * yscale : 2.0f;
    float yinv = yscale > 1.0f ? 1.0f / yscale : 1.0f;
    int ymax_k = (int)ceilf(ysupp) * 2 + 2;
    float* yw = (float*)malloc((size_t)ymax_k * sizeof(float));
    if (!yw) {
        free(tmp);
        return -1;
    }
    for (int dy = 0; dy < dst_h; dy++) {
        float center = ((float)dy + 0.5f) * yscale;
        int ymin = (int)(center - ysupp + 0.5f);
        if (ymin < 0) ymin = 0;
        int ymax = (int)(center + ysupp + 0.5f);
        if (ymax > src_h) ymax = src_h;
        int k = ymax - ymin;
        float wsum = 0.0f;
        for (int i = 0; i < k; i++) {
            float w = vis_cubic_w(((float)(ymin + i) + 0.5f - center) * yinv);
            yw[i] = w;
            wsum += w;
        }
        float inv_w = wsum != 0.0f ? 1.0f / wsum : 0.0f;
        for (int i = 0; i < k; i++) yw[i] *= inv_w;
        uint8_t* drow = dst + (size_t)dy * dst_w * 3;
        for (int dx = 0; dx < dst_w; dx++) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int i = 0; i < k; i++) {
                const float* s = tmp + ((size_t)(ymin + i) * dst_w + dx) * 3;
                float w = yw[i];
                r += w * s[0];
                g += w * s[1];
                b += w * s[2];
            }
            int ri = (int)floorf(r + 0.5f), gi = (int)floorf(g + 0.5f), bi = (int)floorf(b + 0.5f);
            drow[dx * 3 + 0] = (uint8_t)(ri < 0 ? 0 : (ri > 255 ? 255 : ri));
            drow[dx * 3 + 1] = (uint8_t)(gi < 0 ? 0 : (gi > 255 ? 255 : gi));
            drow[dx * 3 + 2] = (uint8_t)(bi < 0 ? 0 : (bi > 255 ? 255 : bi));
        }
    }
    free(yw);
    free(tmp);
    return 0;
}

// Normalize RGB [H, W, 3] to [-1, 1] and pack into patches [gh * gw, 3 * temporal * patch * patch] in 2x2-merge order.
// Layout per patch row: [c][t][py][px] with still frame duplicated across t = 0..temporal-1.
static void vis_patchify_rgb(const uint8_t* rgb, int H, int W, int patch, int merge, int temporal, float* out) {
    int gh = H / patch, gw = W / patch;
    int bh = gh / merge, bw = gw / merge;
    int pp = patch * patch;
    int row_len = 3 * temporal * pp;
    int idx = 0;
    for (int br = 0; br < bh; br++) {
        for (int bc = 0; bc < bw; bc++) {
            for (int ir = 0; ir < merge; ir++) {
                for (int ic = 0; ic < merge; ic++) {
                    int gr = br * merge + ir, gc = bc * merge + ic;
                    float* dst = out + (size_t)idx * row_len;
                    for (int c = 0; c < 3; c++) {
                        for (int py = 0; py < patch; py++) {
                            const uint8_t* srow = rgb + ((size_t)(gr * patch + py) * W + gc * patch) * 3;
                            for (int px = 0; px < patch; px++) {
                                float v = (float)srow[px * 3 + c] * (1.0f / 127.5f) - 1.0f;
                                for (int t = 0; t < temporal; t++)
                                    dst[(c * temporal + t) * pp + py * patch + px] = v;
                            }
                        }
                    }
                    idx++;
                }
            }
        }
    }
}

// Bilinear align_corners=True position embedding indices [N * 4] and weights [N * 4] for side x side table.
static void vis_pos_weights(int gh, int gw, int merge, int side, uint32_t* idx4, float* w4) {
    int bh = gh / merge, bw = gw / merge;
    double h_den = gh > 1 ? (double)(gh - 1) : 1.0;
    double w_den = gw > 1 ? (double)(gw - 1) : 1.0;
    int n = 0;
    for (int br = 0; br < bh; br++) {
        for (int bc = 0; bc < bw; bc++) {
            for (int ir = 0; ir < merge; ir++) {
                for (int ic = 0; ic < merge; ic++) {
                    int r = br * merge + ir, c = bc * merge + ic;
                    double hs = (double)r * (side - 1) / h_den;
                    double ws = (double)c * (side - 1) / w_den;
                    int h0 = (int)floor(hs), w0 = (int)floor(ws);
                    int k = 0;
                    for (int dh = 0; dh < 2; dh++) {
                        for (int dw = 0; dw < 2; dw++) {
                            int hi = h0 + dh, wi = w0 + dw;
                            if (hi < 0) hi = 0;
                            if (hi >= side) hi = side - 1;
                            if (wi < 0) wi = 0;
                            if (wi >= side) wi = side - 1;
                            double wh = 1.0 - fabs(hs - (h0 + dh));
                            double ww = 1.0 - fabs(ws - (w0 + dw));
                            if (wh < 0.0) wh = 0.0;
                            if (ww < 0.0) ww = 0.0;
                            idx4[n * 4 + k] = (uint32_t)(hi * side + wi);
                            w4[n * 4 + k] = (float)(wh * ww);
                            k++;
                        }
                    }
                    n++;
                }
            }
        }
    }
}

// 2D axial RoPE cos/sin [N, head_dim / 2] for 2x2-merge-block patch order.
// Matches vision_ref.py VisionTower.rope2d: half = head_dim / 2 (36), quarter = half / 2 (18).
// First 18 freqs use row, next 18 use col; theta = 10000.0.
static void vis_rope2d(int gh, int gw, int merge, int head_dim, float theta, float* cos_tab, float* sin_tab) {
    int half = head_dim / 2;
    int quarter = half / 2;
    float inv[64];
    for (int i = 0; i < quarter; i++) inv[i] = (float)(1.0 / pow((double)theta, (double)(2 * i) / (double)half));
    int bh = gh / merge, bw = gw / merge;
    int n = 0;
    for (int br = 0; br < bh; br++) {
        for (int bc = 0; bc < bw; bc++) {
            for (int ir = 0; ir < merge; ir++) {
                for (int ic = 0; ic < merge; ic++) {
                    float r = (float)(br * merge + ir);
                    float c = (float)(bc * merge + ic);
                    float* co = cos_tab + (size_t)n * half;
                    float* si = sin_tab + (size_t)n * half;
                    for (int i = 0; i < quarter; i++) {
                        float ah = r * inv[i], aw = c * inv[i];
                        co[i] = cosf(ah);
                        si[i] = sinf(ah);
                        co[quarter + i] = cosf(aw);
                        si[quarter + i] = sinf(aw);
                    }
                    n++;
                }
            }
        }
    }
}

#endif
