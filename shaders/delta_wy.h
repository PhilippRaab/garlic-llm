// One workgroup per value head. Four C x 128 float tiles, then space for one FP32 state per head.
#define WY_C 32
#define WY_K_LD (DK + 4)
#define WY_STATE (4 * WY_C * DV)
#define WY_STRIDE (WY_STATE + DK * DV)

static inline __attribute__((always_inline))
float wy_sum16(local float* red, float v, uint t) {
    red[t] = v;
    BARRIER();
    for (uint s = 8; s; s >>= 1) {
        if ((t & 15) < s) red[t] += red[t + s];
        BARRIER();
    }
    float sum = red[t & ~15u];
    BARRIER();
    return sum;
}

static inline __attribute__((always_inline))
void delta_wy(global const float* x, global const float* A, global const float* dt_bias, global const float* gw,
              global float* out, uint n_kh, uint n_vh, float eps, uint ldx, uint rows, global float* scratch,
              global float* state, local float* keys, local float* coeff, local float* inv, local float* att,
              local float* red, local float* beta, local float* log_g, local float* g, local float* tail,
              local float* proj) {
    uint h = GID, t = LID, kh = h / (n_vh / n_kh);
    uint kd = n_kh * DK, vd = n_vh * DV;
    uint vi = t & 127, half_r = (t >> 7) * (WY_C / 2);
    global float* q = scratch;
    global float* w = q + WY_C * DV;
    global float* ws = w + WY_C * DV;
    global float* qs = ws + WY_C * DV;
    float Ah = A[h], dth = dt_bias[h];

    for (uint c0 = 0; c0 < rows; c0 += WY_C) {
        uint n = rows - c0 < WY_C ? rows - c0 : WY_C;
        global const float* xc = x + (ulong)c0 * ldx;
        global const float* v = xc + 2 * kd + h * DV;
        uint lane = t & 15, is_k = (t >> 4) & 1;
        for (uint i = t >> 5; i < WY_C; i += 8) {
            float src[DK / 16], ss = 0.0f;
#pragma unroll
            for (uint j = 0; j < DK / 16; j++) {
                float z = i < n ? xc[(ulong)i * ldx + is_k * kd + kh * DK + lane + 16 * j] : 0.0f;
                src[j] = z;
                ss += z * z;
            }
            float scale = rsq(wy_sum16(red, ss, t) + 1e-6f);
            if (!is_k) scale *= 0.08838834764831845f;
#pragma unroll
            for (uint j = 0; j < DK / 16; j++) {
                if (is_k) keys[i * WY_K_LD + lane + 16 * j] = src[j] * scale;
                else q[i * DK + lane + 16 * j] = src[j] * scale;
            }
        }
        if (t < n) {
            global const float* ba = xc + (ulong)t * ldx + 2 * kd + 2 * vd + h;
            beta[t] = 1.0f / (1.0f + exp_(-ba[0]));
            float sp = ba[n_vh] + dth;
            sp = sp > 20.0f ? sp : __builtin_log2f(1.0f + exp_(sp)) * 0.69314718f;
            log_g[t] = Ah * sp;
        }
        BARRIER();
        if (t < n) {
            float prefix = 0.0f, suffix = 0.0f;
            for (uint j = 0; j <= t; j++) prefix += log_g[j];
            for (uint j = t + 1; j < n; j++) suffix += log_g[j];
            g[t] = exp_(prefix);
            tail[t] = exp_(suffix);
        }
        // The causal scores and I + A. Sum the log-decays over (j, i] directly to avoid subtracting prefixes.
        uint j = t & (WY_C - 1);
        for (uint i = t / WY_C; i < n; i += 256 / WY_C) {
            if (j <= i) {
                float kk = 0.0f, qk = 0.0f, diff = 0.0f;
                for (uint m = j + 1; m <= i; m++) diff += log_g[m];
#pragma unroll 4
                for (uint k = 0; k < DK; k++) {
                    float kj = keys[j * WY_K_LD + k];
                    kk += keys[i * WY_K_LD + k] * kj;
                    qk += q[i * DK + k] * kj;
                }
                float d = exp_(diff);
                coeff[i * WY_C + j] = j == i ? 1.0f : beta[i] * d * kk;
                att[i * WY_C + j] = d * qk;
            }
        }
        BARRIER();
        // Independent forward solves, one column per lane; the diagonal of the inverse is one.
        if (t < n) {
            inv[t * WY_C + t] = 1.0f;
            for (uint i = t + 1; i < n; i++) {
                float a = -coeff[i * WY_C + t];
                for (uint k = t + 1; k < i; k++) a -= coeff[i * WY_C + k] * inv[k * WY_C + t];
                inv[i * WY_C + t] = a;
            }
        }
        BARRIER();
        for (uint p = t; p < n * DK; p += 256) {
            uint i = p / DK, k = p % DK;
            float a = 0.0f;
            for (uint m = 0; m <= i; m++) a += inv[i * WY_C + m] * (beta[m] * g[m]) * keys[m * WY_K_LD + k];
            w[p] = a;
        }
        BARRIER();
        // W S and Q S: tile the reduction dimension by eight. Each half owns 16 token rows.
        float wa[WY_C / 2] = {0}, qa[WY_C / 2] = {0};
        for (uint k0 = 0; k0 < DK; k0 += 8) {
            uint r = t & (WY_C - 1), k = t / WY_C;
            proj[t] = r < n ? w[r * DK + k0 + k] : 0.0f;
            proj[256 + t] = r < n ? q[r * DK + k0 + k] : 0.0f;
#pragma unroll
            for (uint i = 0; i < 4; i++) coeff[i * 256 + t] = state[k0 * DV + i * 256 + t];
            BARRIER();
#pragma clang loop unroll(disable)
            for (uint j = 0; j < 8; j++) {
                float s = coeff[j * DV + vi];
#pragma unroll
                for (uint i = 0; i < WY_C / 2; i++) {
                    wa[i] += proj[j * WY_C + half_r + i] * s;
                    qa[i] += proj[256 + j * WY_C + half_r + i] * s;
                }
            }
            BARRIER();
        }
#pragma unroll
        for (uint i = 0; i < WY_C / 2; i++) {
            if (half_r + i < n) {
                uint p = (half_r + i) * DV + vi;
                ws[p] = wa[i];
                qs[p] = qa[i];
            }
        }
        BARRIER();
        // D = U - W S, reusing the now-dead Q tile.
        for (uint p = t; p < n * DV; p += 256) {
            uint i = p / DV, col = p % DV;
            float u = 0.0f;
            for (uint m = 0; m <= i; m++) u += inv[i * WY_C + m] * beta[m] * v[(ulong)m * ldx + col];
            q[p] = u - ws[p];
        }
        BARRIER();
        // Causal attention times D plus the decayed Q S term.
        for (uint p = t; p < n * DV; p += 256) {
            uint i = p / DV, col = p % DV;
            float o = g[i] * qs[p];
            for (uint m = 0; m <= i; m++) o += att[i * WY_C + m] * q[m * DV + col];
            w[p] = o;
        }
        BARRIER();
        for (uint i = t >> 4; i < WY_C; i += 16) {
            float o[DV / 16], ss = 0.0f;
#pragma unroll
            for (uint k = 0; k < DV / 16; k++) {
                o[k] = i < n ? w[i * DV + lane + 16 * k] : 0.0f;
                ss += o[k] * o[k];
            }
            float rr = rsq(wy_sum16(red, ss, t) / (float)DV + eps);
            if (i < n) {
#pragma unroll
                for (uint k = 0; k < DV / 16; k++) {
                    uint col = lane + 16 * k;
                    float z = v[(ulong)i * ldx + vd + col];
                    out[(ulong)(c0 + i) * vd + h * DV + col] =
                        o[k] * rr * gw[col] * (z / (1.0f + exp_(-z)));
                }
            }
        }
        // S_next = g_last S + K^T diag(tail) D, with eight state rows per thread per tile.
        float decay = g[n - 1];
        for (uint k0 = (t >> 7) * 8; k0 < DK; k0 += 16) {
            float st[8];
#pragma unroll
            for (uint k = 0; k < 8; k++) st[k] = state[(k0 + k) * DV + vi] * decay;
            for (uint i = 0; i < n; i++) {
                float d = tail[i] * q[i * DV + vi];
#pragma unroll
                for (uint k = 0; k < 8; k++) st[k] += keys[i * WY_K_LD + k0 + k] * d;
            }
#pragma unroll
            for (uint k = 0; k < 8; k++) state[(k0 + k) * DV + vi] = st[k];
        }
        BARRIER();
    }
}

#define WY_LOCAL                                                                                                    \
    local float keys[WY_C * WY_K_LD], coeff[WY_C * WY_C], inv[WY_C * WY_C], att[WY_C * WY_C];                         \
    local float red[256], beta[WY_C], log_g[WY_C], g[WY_C], tail[WY_C], proj[512]

#define WY_RUN delta_wy(x, A, dt_bias, gw, out, n_kh, n_vh, eps, ldx, rows, scratch, state, keys, coeff, inv, att,    \
                       red, beta, log_g, g, tail, proj)
