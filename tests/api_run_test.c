// Host test for chat/api_run.inc (the API's model side), with a mock engine and tokenizer, so the job logic runs
// without the PS4. The real file is included as main.c includes it. Every test runs twice: one token per step
// (engine_run), and several per step as with the MTP head (engine_spec_step).
// chat/api_proto.c is included too, so that its allocations can be made to fail (test_alloc_failures).
// Build and run: gcc -std=gnu99 -Wall -Wextra -g -fsanitize=address,undefined -I chat tests/api_run_test.c -o build/api_run_test && build/api_run_test
// (on Windows: zig cc instead of gcc, -fsanitize=undefined only)
// The 27B's side: the same with -DGARLIC_27B (-o build/api_run27_test). Its kept state is the engine's parked state
// (engine_park_save), and a mock model with a state of its own answers (test27_*): every request is run twice from the
// same point, from the kept state and reading the whole prompt, and the two answers must be the same.
// The 9B's second kept state (the engine's pin, with a second block of GPU memory) has a mock model too (test_pin).
// The conversation on the disk (chat/conv_disk.c, included here with its real files, in the folder given as the
// first argument, or build): test_conv and test27_conv.
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "api.h"
#include "api_proto.h"

// ---- mock model and tokenizer ----------------------------------------------------------------------------------------
#define IM_START 1000u
#define IM_END 1001u
#define THINK 1002u
#define THINK_END 1003u
#define EOS2 1004u
#ifdef GARLIC_VISION
#define ENGINE_VISION_START 248053u
#define ENGINE_VISION_END 248054u
#define ENGINE_IMAGE_PAD 248056u
#endif

typedef struct {
    int qwen35, ctx_limit;
    uint32_t eos, eos2;
    char error[160];
    struct {
        uint64_t ws_begin, ws_end;   // the dictation's work memory (0, 0: none, so the API keeps no state)
    } asr;
#ifdef GARLIC_27B
    int packs, pack_cur;          // (no lm_head slot: engine_lm_pack is never called)
    int park_n;                   // the parked state (engine.h park_*)
    uint64_t park_buf;
    uint32_t park_floor;
    uint32_t park_reach;          // the test's: the park's floor, 0 = no place for it
    int a27_state, a27_head;
#endif
    uint64_t pin_cap;             // the second kept state's place (engine.h pin_*; 0: none, as without a second block)
    int pin_n;
#ifdef GARLIC_VISION
    int vis_ready;
#endif
} MockEngine;
static MockEngine eng = {.qwen35 = 1, .ctx_limit = 4096, .eos = 1005, .eos2 = EOS2};
static int api_snap_n;   // (main.c's)
static int saves, restores, restored_at;   // the state copies of the mock engine, and where reading went on after one
static int pin_saves, pin_loads;
#ifdef GARLIC_VISION
static int vis_enc_calls, vis_img_calls, vis_last_slot0, vis_last_lh, vis_last_lw;
static int engine_vision_ready(const MockEngine* e) { return e->vis_ready; }
static int engine_vision_encode(MockEngine* e, const uint8_t* bytes, size_t n, int max_pixels, float** out_rows,
                                int* out_lh, int* out_lw) {
    (void)max_pixels;
    if (!bytes || n < 8) {
        snprintf(e->error, sizeof(e->error), "bad image bytes");
        return -1;
    }
    vis_enc_calls++;
    *out_lh = 2;
    *out_lw = 3;
    *out_rows = (float*)calloc(2 * 3 * 4, sizeof(float));
    if (!*out_rows) return -1;
    return 0;
}
static int engine_image(MockEngine* e, int slot0, int lh, int lw, const float* rows) {
    (void)e;
    if (!rows || lh <= 0 || lw <= 0 || slot0 < 0) return -1;
    vis_img_calls++;
    vis_last_slot0 = slot0;
    vis_last_lh = lh;
    vis_last_lw = lw;
    return 0;
}
#endif
#ifndef GARLIC_27B
// ---- the 9B: a mock model with a state worth keeping ---------------------------------------------------------------
// The model's state is a hash of every id fed, in order (m_state); its attention cache the ids by position (m_kv).
// With model_on it draws every token from both (m_draw): a state put back at the wrong place, or a cache that
// something else wrote meanwhile, gives another reply than reading the whole prompt. The two kept states are copies
// of m_state: the dictation memory's (m_snap) and the engine's pin (m_pin), which a write before it drops.
static int model_on;
static uint32_t m_state, m_kv[65536], m_snap, m_pin;
static uint32_t m_mix(uint32_t h, uint32_t v) {
    h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h * 0x85ebca6bu;
}
static void m_feed(uint32_t id, int p) {
    m_state = m_mix(m_state, id);
    m_kv[p] = id;
}
static uint32_t m_draw(int p, float temperature, unsigned sd) {   // the token after position p
    (void)temperature, (void)sd;   // (the 9B's seed moves on with every piece read: the tests draw at temperature 0)
    uint32_t h = m_state;
    for (int q = 0; q <= p; q++) h = m_mix(h, m_kv[q]);
    h = m_mix(h, 7);
    return h % 40 == 0 ? IM_END : 'a' + 1 + h % 26;
}
static void m_touch(MockEngine* e, int pos0, int n) {   // (engine_kv_touch)
    (void)n;
    if (e->pin_n && pos0 < e->pin_n) e->pin_n = 0;
}
static uint64_t engine_state_size(const MockEngine* e) {
    (void)e;
    return 4096;
}
// (with a real work memory, test_conv's m_ws, the state's 4096 bytes are there: the state itself and words that
// follow from it, so a state read back from the disk is the one that was kept or is seen not to be)
static int engine_state_copy(MockEngine* e, uint64_t buf, int save) {
    (void)e;
    uint32_t* w = (uint32_t*)(uintptr_t)buf;
    if (save) {
        saves++, m_snap = m_state;
        for (int i = 0; w && i < 1024; i++) w[i] = i ? m_mix(m_state, (uint32_t)i) : m_state;
    } else {
        if (w) m_snap = w[0];
        for (int i = 1; w && i < 1024; i++)
            if (w[i] != m_mix(m_snap, (uint32_t)i)) m_snap ^= 0x5a5a5a5au;
        restores++, restored_at = -2, m_state = m_snap;   // (the next prompt call says where it goes on)
    }
    return 0;
}
static uint32_t m_ws[1024];            // the dictation's work memory, when the test gives it one
static int engine_pin_save(MockEngine* e, int n) {
    e->pin_n = 0;
    if (!e->pin_cap || n <= 0) return -1;
    m_pin = m_state;
    e->pin_n = n;
    pin_saves++;
    return 0;
}
static int engine_pin_load(MockEngine* e) {
    if (!e->pin_n) return -1;
    m_state = m_pin;
    pin_loads++, restored_at = -2;
    return 0;
}
static void engine_pin_drop(MockEngine* e) { e->pin_n = 0; }
#endif
#ifdef GARLIC_27B
#include "code_mode.h"
static int engine_lm_pack(MockEngine* e, int code) {
    (void)e, (void)code;
    return 0;
}

// ---- the 27B: the engine's parked state, and a mock model with a state worth keeping ------------------------------
// The model's "Gated DeltaNet state" is a hash of every id fed, in order (m_state); its attention cache the ids by
// position (m_kv); its windowed layers a ring of M_RING slots that a position sees M_WIN back (m_ring: position, id).
// With model_on it draws every token from all three (m_draw): a state put back at the wrong place, a cache that
// something else wrote meanwhile, a ring not put back or a seed that differs give another reply than reading the whole
// prompt. The park is where the engine's is: writes past park_reach reach it (they spoil m_park, and drop it).
#define M_WIN 48
#define M_RING 64
static int model_on, park_rings_off;   // (park_rings_off: a park without the rings, to see that the test notices)
static uint32_t m_state, m_kv[32768], m_ring[M_RING][2];
typedef struct {
    uint32_t state, ring[M_RING][2];
} MockCopy;
static MockCopy m_park, m_pin;
static uint32_t m_mix(uint32_t h, uint32_t v) {
    h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h * 0x85ebca6bu;
}
static void m_feed(uint32_t id, int p) {
    m_state = m_mix(m_state, id);
    m_kv[p] = id;
    m_ring[p % M_RING][0] = (uint32_t)p, m_ring[p % M_RING][1] = id;
}
static uint32_t m_draw(int p, float temperature, unsigned sd) {   // the token after position p
    uint32_t h = m_state;
    for (int q = 0; q <= p; q++) h = m_mix(h, m_kv[q]);
    for (int q = p - M_WIN + 1 > 0 ? p - M_WIN + 1 : 0; q <= p; q++)
        h = m_mix(h, m_ring[q % M_RING][0] == (uint32_t)q ? m_ring[q % M_RING][1] : 0xdeadu);
    if (temperature > 0.0f) h = m_mix(h, sd);
    h = m_mix(h, 7);
    return h % 40 == 0 ? IM_END : 'a' + 1 + h % 26;
}
static void m_touch(MockEngine* e, int pos0, int n) {   // (engine_kv_touch)
    if (e->pin_n && pos0 < e->pin_n) e->pin_n = 0;
    if (e->park_n && (pos0 < e->park_n || pos0 + n > (int)e->park_floor)) e->park_n = 0;
    if (e->park_reach && pos0 + n > (int)e->park_reach) m_park.state ^= 0x5bd1e995u;   // (the cache wrote there)
}
static int engine_park_room(const MockEngine* e, int n, uint32_t* reach) {
    uint32_t floor = e->a27_state || e->a27_head ? 0 : e->park_reach;
    if (reach) *reach = floor;
    return n > 0 && n <= (int)floor;
}
static uint64_t engine_park_bytes(const MockEngine* e) {
    (void)e;
    return sizeof(m_park);
}
static uint64_t engine_park_buf(MockEngine* e, int n) {
    e->park_n = 0;
    e->park_buf = engine_park_room(e, n, &e->park_floor) ? (uint64_t)(uintptr_t)&m_park : 0;
    return e->park_buf;
}
static int engine_park_save(MockEngine* e, int n) {
    if (!engine_park_buf(e, n)) return -1;
    m_park.state = m_state;
    memcpy(m_park.ring, m_ring, sizeof(m_ring));
    e->park_n = n, e->park_floor = e->park_reach;
    saves++;
    return 0;
}
static int engine_park_load(MockEngine* e) {
    if (!e->park_n || !e->park_buf) return -1;
    m_state = m_park.state;
    if (!park_rings_off) memcpy(m_ring, m_park.ring, sizeof(m_ring));
    restores++, restored_at = -2;
    return 0;
}
static int engine_pin_save(MockEngine* e, int n) {
    if (!e->pin_cap || n <= 0) return -1;
    m_pin.state = m_state;
    memcpy(m_pin.ring, m_ring, sizeof(m_ring));
    e->pin_n = n;
    pin_saves++;
    return 0;
}
static int engine_pin_load(MockEngine* e) {
    if (!e->pin_n) return -1;
    m_state = m_pin.state;
    memcpy(m_ring, m_pin.ring, sizeof(m_ring));
    pin_loads++, restored_at = -2;
    return 0;
}
static void engine_pin_drop(MockEngine* e) { e->pin_n = 0; }
static int engine_park_restore(MockEngine* e, int n) {
    if (e->park_buf != (uint64_t)(uintptr_t)&m_park || !engine_park_room(e, n, &e->park_floor)) return -1;
    e->park_n = n;
    return engine_park_load(e);
}
#endif

// ---- the conversation on the disk: the real files, the mock model's cache and state --------------------------------
#include "../chat/conv_disk.c"
#ifdef GARLIC_27B
#define TEST_CONV_NAME "api_run27_test_conv"
#else
#define TEST_CONV_NAME "api_run_test_conv"
#endif
static char conv_prefix[400] = "build/" TEST_CONV_NAME;
#define API_CONV_PREFIX conv_prefix
static int conv_on, conv_loads;        // the mock's cache is one that is kept; caches read back from the disk
static uint32_t m_model = 1;           // (another model: another name in the files)
static uint64_t m_weights = 5;         // (the hash of the weights file's pieces; 0: the file cannot be read)
static const char* m_app = "1.21";
static const char* app_version(void) { return m_app; }
static uint32_t engine_conv_pos_bytes(const MockEngine* e) {
    (void)e;
    return conv_on ? 4 : 0;
}
static int engine_conv_runs(void* e, uint32_t pos0, uint32_t n, ConvRunFn run, void* io) {
    (void)e;
    return (uint64_t)pos0 + n > sizeof(m_kv) / sizeof(*m_kv) ? -1 : run(io, &m_kv[pos0], 4ull * n);
}
static void engine_conv_sig(const MockEngine* e, const char* app, ConvSig* sig) {
    memset(sig, 0, sizeof(*sig));
    sig->format = CONV_FORMAT, sig->per_pos = 4;
#ifdef GARLIC_27B
    sig->state_bytes = (uint32_t)engine_park_bytes(e);
#else
    sig->state_bytes = (uint32_t)engine_state_size(e);
#endif
    sig->idx_hash = m_model, sig->weights_hash = m_weights;
    if (!m_weights) sig->per_pos = 0;
    snprintf(sig->app, sizeof(sig->app), "%s", app);
}
static void engine_conv_loaded(MockEngine* e, int n) {
    m_touch(e, 0, n);
    conv_loads++;
}
typedef struct {
    int dummy;
} Tokenizer;
static Tokenizer tok;
static int pos, need_close, hist_n, hist_done, thinking, think_turn, sys_pre, msgs_cleared;
static unsigned seed = 1;
static uint32_t next_token;
typedef struct {
    int scroll;
} ChatView;
static ChatView view;
static int fail_engine_at = -1;   // the engine fails on this call (-1: never)
#define GARLIC_SPEC 1             // (as the 9B app: api_run.inc asks spec_active before every step)
static int spec_on;               // the mock MTP head is on: a step keeps up to spec_keep tokens of its draft
static int spec_keep = 2;
static int next_pos, pos_errors;  // where the next token must go; steps given another position
static int ctx_errors;            // tokens given a position past the context window (eng.ctx_limit)
static int fed;                   // tokens of the reply fed to the model
// what main.c shows of a job: begun and ended (they must pair), and Circle held from stop_at tokens on (-1: never)
static int chat_begun, chat_ended, chat_replies, stop_at = -1;
// the console's reasoning setting (R3) and its cap, as main.c has them
static int think_on, think_cap = 1024;
#define THINK_T 0.7f
#define THINK_CLOSE "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
static float first_temp, last_temp;   // the temperature of the prompt, and of the last step
static int close_fed;                 // ids fed in one go after the prompt (the closing sentence of a cut reasoning)
static uint32_t prompt_last;          // the prompt's last id
static uint32_t prompt_hash;          // all of the prompt's ids (test_alloc_failures: never a prompt cut short)

// Scripted reply: the model emits script[k], then IM_END. Tokens 500/501 are the two halves of "é".
static const uint32_t* script;
static int script_len, script_k, engine_calls, prompt_len_seen;
static char wire[1 << 16];
static size_t wire_n;
static int wire_fail;   // the client has gone: sends fail
static int sends_left = -1;   // sends that still succeed (-1: all)

int api_send(int fd, const char* p, size_t n) {
    (void)fd;
    if (wire_fail) return -1;
    if (sends_left == 0) return -1;
    if (sends_left > 0) sends_left--;
    if (wire_n + n >= sizeof(wire)) return -1;
    memcpy(wire + wire_n, p, n);
    wire_n += n;
    wire[wire_n] = 0;
    return 0;
}
const char* api_model(void) { return "Qwen3.5-9B"; }
static int client_left;   // the client of a waiting request has closed its connection
static int gone_after = -1;   // the client closes its connection once this many tokens of the reply are fed
int api_client_gone(int fd) {
    (void)fd;
    return client_left || (gone_after >= 0 && fed >= gone_after);
}
static void say(const char* fmt, ...) {
    (void)fmt;
}
static double now(void) { return 0; }
static int prompt_phase;   // between api_chat_begin and api_chat_reply: the engine reads the prompt
static void api_chat_begin(void) {   // (the real one clears the conversation)
    chat_begun++, msgs_cleared++;
    prompt_phase = 1, prompt_len_seen = 0, prompt_hash = 0;
}
static void api_chat_reply(void) {   // (the reply begins with the token the prompt's last piece drew)
    chat_replies++, prompt_phase = 0;
    if (script_k < script_len) script_k++;
}
static int api_chat_step(int produced) { return stop_at >= 0 && produced >= stop_at; }
static void api_chat_end(void) { chat_ended++, prompt_phase = 0; }
static int tok_encode(const Tokenizer* t, const char* s, uint32_t* out, int max);
// as main.c
static int encode_into(uint32_t* ids, int n, int max, const char* text) { return n + tok_encode(&tok, text, ids + n, max - n); }
static void engine_reset(MockEngine* e) {
    (void)e;
    m_state = 0;
}

// one byte per token (id = byte + 1), so prompts are easy to count
static int tok_encode(const Tokenizer* t, const char* s, uint32_t* out, int max) {
    (void)t;
    int n = 0;
    for (const char* p = s; *p && n < max; p++) out[n++] = (uint8_t)*p + 1;
    return n;
}
static int tok_piece(const Tokenizer* t, uint32_t id, const uint8_t** bytes) {
    (void)t;
    static const uint8_t e_lead[] = {0xC3}, e_tail[] = {0xA9};
    if (id == 500) {
        *bytes = e_lead;
        return 1;
    }
    if (id == 501) {
        *bytes = e_tail;
        return 1;
    }
    if (id >= 1000) {
        *bytes = NULL;
        return 0;
    }
    static uint8_t one[1];
    one[0] = (uint8_t)(id - 1);
    *bytes = one;
    return 1;
}

#define ENGINE_RUN_CONT 1   // as engine.h's
// the prompt pieces of the current job: 1 if the token after the piece was drawn (the piece ends its range), and
// the pieces that continue one (ENGINE_RUN_CONT)
static int piece_sample[64], piece_cont[64], npieces;
static int engine_run_ex(MockEngine* e, const uint32_t* tokens, int n, int pos0, float temperature, unsigned sd,
                         uint32_t* next, int flags) {
    (void)sd;
    engine_calls++;
    if (engine_calls == fail_engine_at) {
        snprintf(e->error, sizeof(e->error), "mock GPU fault");
        return -1;
    }
    if (prompt_phase) {   // the prompt, in pieces: from 0, or from where a restored state left it
        if (npieces < 64) {
            piece_sample[npieces] = next != NULL;
            piece_cont[npieces++] = (flags & ENGINE_RUN_CONT) != 0;
        }
        if (pos0 == 0) next_pos = 0;
        if (restored_at == -2) restored_at = pos0, next_pos = pos0;
        prompt_len_seen += n, first_temp = temperature, prompt_last = tokens[n - 1];
        for (int k = 0; k < n; k++) prompt_hash = prompt_hash * 31 + tokens[k];
    } else {
        if (n > 1) close_fed++;
        fed += n;
    }
    last_temp = temperature;
    if (pos0 != next_pos) pos_errors++;
    if (pos0 + n > e->ctx_limit) ctx_errors++;
    next_pos += n;
    m_touch(e, pos0, n);
    for (int k = 0; k < n; k++) m_feed(tokens[k], pos0 + k);
    if (!next) return 0;   // a prompt piece more pieces follow: nothing draws the token after its last one
    if (prompt_phase) *next = script_k < script_len ? script[script_k] : IM_END;   // (taken when the reply begins)
    else if (script_k < script_len) *next = script[script_k++];
    else *next = IM_END;
    if (model_on) *next = m_draw(pos0 + n - 1, temperature, sd);
    return 0;
}
static int engine_run(MockEngine* e, const uint32_t* tokens, int n, int pos0, float temperature, unsigned sd,
                      uint32_t* next) {
    return engine_run_ex(e, tokens, n, pos0, temperature, sd, next, 0);
}

// as engine_spec.inc: tok goes in at pos0, up to max_new - 1 tokens of the draft are kept, and the next one is drawn
static int spec_active(const MockEngine* e) {
    (void)e;
    return spec_on;
}
static int engine_spec_step(MockEngine* e, uint32_t tk, int pos0, float temperature, unsigned sd, int max_new,
                            uint32_t* out, int* n_out, uint32_t* next) {
    (void)tk;
    (void)sd;
    last_temp = temperature;
    engine_calls++;
    if (engine_calls == fail_engine_at) {
        snprintf(e->error, sizeof(e->error), "mock GPU fault");
        return -1;
    }
    int k = 0;
    // as engine_spec27.inc: rows pos0 .. pos0 + K checked (written), row r drawn with seed + r, no special token drafted
    m_touch(e, pos0, 1 + (spec_keep < max_new - 1 ? spec_keep : max_new - 1));
    m_feed(tk, pos0);
    if (model_on) {
        uint32_t d = m_draw(pos0, temperature, sd);
        while (k < spec_keep && k < max_new - 1 && d < 1000) {
            out[k] = d;
            m_feed(d, pos0 + 1 + k);
            k++;
            d = m_draw(pos0 + k, temperature, sd + (unsigned)k);
        }
        *n_out = k;
        if (pos0 != next_pos) pos_errors++;
        if (pos0 + 1 + k > e->ctx_limit) ctx_errors++;
        next_pos += 1 + k;
        fed += 1 + k;
        *next = d;
        return 0;
    }
    while (k < spec_keep && k < max_new - 1 && script_k < script_len) out[k++] = script[script_k++];
    for (int i = 0; i < k; i++) m_feed(out[i], pos0 + 1 + i);
    *n_out = k;
    if (pos0 != next_pos) pos_errors++;
    if (pos0 + 1 + k > e->ctx_limit) ctx_errors++;
    next_pos += 1 + k;
    fed += 1 + k;
    if (script_k < script_len) *next = script[script_k++];
    else *next = IM_END;
    return 0;
}

static int caches_freed;   // (ui.c's: the modal screens' copies given back, before a request is read once more)
static void ui_free_caches(void) { caches_freed++; }

#include <pthread.h>
typedef pthread_t OrbisPthread;
typedef pthread_attr_t OrbisPthreadAttr;
static int scePthreadAttrInit(OrbisPthreadAttr* a) { return pthread_attr_init(a); }
static int scePthreadAttrSetstacksize(OrbisPthreadAttr* a, size_t n) { return pthread_attr_setstacksize(a, n < 131072 ? 131072 : n); }
static int scePthreadCreate(OrbisPthread* t, OrbisPthreadAttr* a, void* (*fn)(void*), void* arg, const char* nm) {
    (void)nm;
    return pthread_create(t, a, fn, arg);
}
static int scePthreadJoin(OrbisPthread t, void** r) { return pthread_join(t, r); }

// Allocations of api_proto.c and api_run.inc: the fail_alloc_at-th one fails (0: none)
static int fail_alloc_at, alloc_n;
static int alloc_fails(void) { return fail_alloc_at && ++alloc_n == fail_alloc_at; }
static void* test_malloc(size_t n) { return alloc_fails() ? NULL : malloc(n); }
static void* test_realloc(void* p, size_t n) { return alloc_fails() ? NULL : realloc(p, n); }
#define malloc(n) test_malloc(n)
#define realloc(p, n) test_realloc(p, n)
#include "api_proto.c"
#include "api_run.inc"
#undef malloc
#undef realloc

// ---- test helpers --------------------------------------------------------------------------------------------------
static int fails, checks;
#define CHECK(c)                                                              \
    do {                                                                      \
        checks++;                                                             \
        if (!(c)) {                                                           \
            fails++;                                                          \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);               \
        }                                                                     \
    } while (0)

static void run_job(const char* body, const uint32_t* sc, int sc_len) {
    memset(wire, 0, sizeof(wire));
    wire_n = 0;
    script = sc;
    script_len = sc_len;
    script_k = 0;
    engine_calls = 0;
    fed = 0;
    close_fed = 0;
    npieces = 0;
    saves = restores = 0, restored_at = -1;
    pin_saves = pin_loads = 0;
    ApiJob job;
    memset(&job, 0, sizeof(job));
    job.body = (char*)body;
    job.body_len = strlen(body);
    job.fd = 7;
    api_job(&job);
}

static const char* body_of(const char* w) {
    const char* b = strstr(w, "\r\n\r\n");
    return b ? b + 4 : w;
}

// The id of the last reply's i-th tool call: "call_", the reply's id after "chatcmpl-", "_i".
static const char* call_id(int i) {
    static char out[64];
    const char* p = strstr(wire, "\"id\":\"chatcmpl-");
    const char* q = p ? strchr(p + 15, '"') : NULL;
    if (!q) return "?";
    snprintf(out, sizeof(out), "call_%.*s_%d", (int)(q - p - 15), p + 15, i);
    return out;
}

// The error message of the last answer (empty if none).
static const char* error_message(void) {
    static char out[1024];
    const char* m = strstr(wire, "\"error\":{\"message\":\"");
    const char* e = m ? strstr(m, "\",\"type\"") : NULL;
    out[0] = 0;
    long k = (long)strlen("\"error\":{\"message\":\"");
    if (m && e && e - m - k < (long)sizeof(out)) snprintf(out, sizeof(out), "%.*s", (int)(e - m - k), m + k);
    return out;
}

// 1 if text begins with head
static int starts(const char* text, const char* head) { return strncmp(text, head, strlen(head)) == 0; }

// 1 if text has word in it, in any case
static int has_word(const char* text, const char* word) {
    size_t n = strlen(word);
    for (const char* p = text; *p; p++) {
        size_t i = 0;
        while (i < n && p[i] && (p[i] | 32) == word[i]) i++;
        if (i == n) return 1;
    }
    return 0;
}

static void test_completion(void) {
    static const uint32_t sc[] = {'H' + 1, 'o' + 1, 'l' + 1, 'a' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":10}", sc, 4);
    CHECK(strncmp(wire, "HTTP/1.1 200 OK\r\nContent-Type: application/json", 46) == 0);
    CHECK(strstr(wire, "\"content\":\"Hola\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    // prompt (one id per byte in the mock): <im_start> "user" "\n" "hi" <im_end> "\n" = 10;
    // <im_start> "assistant\n" = 11; <think> "\n\n" </think> "\n\n" = 6 (Qwen3.5 without thinking). Total 27.
    CHECK(prompt_len_seen == 27);
    CHECK(strstr(wire, "\"prompt_tokens\":27") != NULL);
    CHECK(strstr(wire, "\"completion_tokens\":4") != NULL);
    CHECK(pos == 0 && msgs_cleared >= 1);
}

static void test_length(void) {
    static const uint32_t sc[] = {'H' + 1, 'e' + 1, 'l' + 1, 'l' + 1, 'o' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":3}", sc, 5);
    CHECK(strstr(wire, "\"content\":\"Hel\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);
    CHECK(strstr(wire, "\"completion_tokens\":3") != NULL);
}

static void test_stream(void) {
    static const uint32_t sc[] = {'A' + 1, 500, 501, 'B' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true}", sc, 4);
    CHECK(strstr(wire, "Content-Type: text/event-stream") != NULL);
    const char* role = strstr(wire, "\"delta\":{\"role\":\"assistant\"}");
    CHECK(role != NULL);
    CHECK(strstr(wire, "\"content\":\"A\"") != NULL);
    // the split é arrives as one event, whole
    CHECK(strstr(wire, "\"content\":\"\xc3\xa9\"") != NULL);
    CHECK(strstr(wire, "\"content\":\"B\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    CHECK(strstr(wire, "data: [DONE]\n\n") != NULL);
    CHECK(strstr(wire, "data: [DONE]\n\n") > strstr(wire, "\"finish_reason\":\"stop\""));
    CHECK(strstr(body_of(wire), "\"content\":\"\xc3\xa9\"") != NULL);
}

static void test_errors(void) {
    int cleared = msgs_cleared, begun = chat_begun;
    run_job("{\"messages\":[]}", NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0);
    CHECK(strstr(wire, "\"type\":\"invalid_request_error\"") != NULL);

    eng.ctx_limit = 100;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":200}", NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0);
    CHECK(strstr(wire, "context_length_exceeded") != NULL);
    // as OpenAI words it, so clients read the window and the prompt's size from it
    CHECK(!strcmp(error_message(), "This model's maximum context length is 100 tokens. However, you requested 226 tokens "
                                   "(26 in the messages, 200 in the completion). Please reduce the length of the "
                                   "messages or completion."));
    eng.ctx_limit = 4096;
    CHECK(msgs_cleared == cleared && chat_begun == begun);   // a refused request leaves the conversation on screen

    static const uint32_t sc[] = {'A' + 1};
    fail_engine_at = 1;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", sc, 1);
    fail_engine_at = -1;
    CHECK(strncmp(wire, "HTTP/1.1 500", 12) == 0);
    CHECK(strstr(wire, "mock GPU fault") != NULL);
    CHECK(pos == 0);
}

static void test_stream_error(void) {
    static const uint32_t sc[] = {'A' + 1, 'B' + 1};
    fail_engine_at = 2;   // the second step (after the first token) fails
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true}", sc, 2);
    fail_engine_at = -1;
    CHECK(strstr(wire, "\"message\":\"mock GPU fault\"") != NULL);
    CHECK(strstr(wire, "data: [DONE]") == NULL);   // a failed stream does not pretend to finish
}

static void test_client_gone(void) {
    // the header and the role event go out; the client leaves before the first text event
    static const uint32_t sc[] = {'A' + 1, 'B' + 1, 'C' + 1};
    memset(wire, 0, sizeof(wire));
    wire_n = 0;
    sends_left = 2;
    script = sc;
    script_len = 3;
    script_k = 0;
    engine_calls = 0;
    ApiJob job;
    memset(&job, 0, sizeof(job));
    const char* body = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true}";
    job.body = (char*)body;
    job.body_len = strlen(body);
    job.fd = 7;
    api_job(&job);
    sends_left = -1;
    CHECK(engine_calls == 1);                       // the prefill only: no more tokens for a client that left
    CHECK(strstr(wire, "data: [DONE]") == NULL);
    CHECK(pos == 0);

    // a request that waited in line, whose client left before its turn: the model does not read it at all
    int begun = chat_begun;
    client_left = 1;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", sc, 3);
    client_left = 0;
    CHECK(engine_calls == 0 && wire_n == 0 && chat_begun == begun);

    // a whole reply (nothing is sent until it ends) whose client closes the connection meanwhile: seen within
    // API_LOOK tokens, and nothing more is written; the same in a tool call that is streamed
    static uint32_t many[400];
    for (int i = 0; i < 400; i++) many[i] = 'a' + 1;
    gone_after = 40;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", many, 400);
    CHECK(fed >= 40 && fed <= 40 + API_LOOK + 3 && wire_n == 0);
    static uint32_t call[400];
    int k = 0;
    call[k++] = TOOL_CALL;
    while (k < 400) call[k++] = 'a' + 1;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true,"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]}", call, 400);
    CHECK(fed >= 40 && fed <= 40 + API_LOOK + 3 && strstr(wire, "data: [DONE]") == NULL);
    gone_after = -1;
    CHECK(pos == 0);
}

// Several tokens per step: the reply is the same, in fewer steps, and never past max_tokens.
static void test_spec(void) {
    if (!spec_on) return;
    static const uint32_t sc[] = {'H' + 1, 'o' + 1, 'l' + 1, 'a' + 1, ' ' + 1, 'P' + 1, 'S' + 1, '4' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":64}", sc, 8);
    CHECK(strstr(wire, "\"content\":\"Hola PS4\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    CHECK(strstr(wire, "\"completion_tokens\":8") != NULL);
    CHECK(engine_calls == 1 + 3);   // the prompt, then H + ol, a + " P", S + 4 (8 steps one token at a time)
    CHECK(fed == 8);

    spec_keep = 8;   // the draft would keep more than max_tokens allows
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}", sc, 8);
    spec_keep = 2;
    CHECK(strstr(wire, "\"content\":\"Hola\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);
    CHECK(strstr(wire, "\"completion_tokens\":4") != NULL);
    CHECK(fed == 4);   // the model read what was written, nothing more

    // a draft never holds the end of the turn; if one did, the reply would end there all the same
    static const uint32_t end_in_draft[] = {'A' + 1, 'B' + 1, IM_END, 'C' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", end_in_draft, 4);
    CHECK(strstr(wire, "\"content\":\"AB\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    CHECK(strstr(wire, "\"completion_tokens\":2") != NULL);
}

// Circle on the controller: the reply ends there, cut short as by max_tokens, and the client gets what was written.
static void test_stop(void) {
    static const uint32_t sc[] = {'A' + 1, 'B' + 1, 'C' + 1, 'D' + 1, 'E' + 1, 'F' + 1};
    stop_at = 2;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", sc, 6);
    // one token per step stops at "AB"; with the MTP head the first step had already given "BCD" (B, C kept; D drawn)
    CHECK(strstr(wire, spec_on ? "\"content\":\"ABCD\"" : "\"content\":\"AB\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);
    CHECK(strstr(wire, "HTTP/1.1 200 OK") != NULL);

    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true}", sc, 6);
    stop_at = -1;
    CHECK(strstr(wire, "\"content\":\"A\"") != NULL);
    CHECK(strstr(wire, "\"content\":\"F\"") == NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);
    CHECK(strstr(wire, "data: [DONE]\n\n") != NULL);   // the stream closes as usual
    CHECK(pos == 0);
}

// The prompt's limit is counted in tokens, and nothing is ever written past api_ids.
static char big[API_IDS + 16384];
static const char* long_body(int text_bytes, int empty_messages, int max_tokens) {
    size_t n = (size_t)sprintf(big, "{\"messages\":[{\"role\":\"user\",\"content\":\"");
    memset(big + n, 'x', (size_t)text_bytes);
    n += (size_t)text_bytes;
    n += (size_t)sprintf(big + n, "\"}");
    for (int i = 0; i < empty_messages; i++) n += (size_t)sprintf(big + n, ",{\"role\":\"user\"}");
    sprintf(big + n, "],\"max_tokens\":%d}", max_tokens);
    return big;
}

static void test_long_prompt(void) {
    int cleared = msgs_cleared, begun = chat_begun;
    // many messages without text after a long one: once more ids than api_ids holds (it used to write past it)
    run_job(long_body(API_IDS - 1768, 509, 1), NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0);
    CHECK(strstr(wire, "context_length_exceeded") != NULL);
    char over[96];
    snprintf(over, sizeof(over), "However, your messages take more than %d tokens.", API_IDS - API_TAIL);
    CHECK(strstr(error_message(), over) != NULL);
    CHECK(engine_calls == 0);
    CHECK(msgs_cleared == cleared && chat_begun == begun);

    // more than the old 15000 bytes of text is fine while the tokens fit the context
    static const uint32_t sc[] = {'O' + 1, 'K' + 1};
    eng.ctx_limit = API_IDS;
    run_job(long_body(15500, 0, 2), sc, 2);
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0);
    // <im_start> "user" "\n" 15500 bytes <im_end> "\n" = 15508, and the assistant's turn 17 (see test_completion)
    CHECK(prompt_len_seen == 15525);
    CHECK(strstr(wire, "\"content\":\"OK\"") != NULL);

    // text that does not fit the ids at all (the encoder stops at the limit: never a cut prompt)
    run_job(long_body(API_IDS + 16, 0, 1), NULL, 0);
    CHECK(strstr(wire, "context_length_exceeded") != NULL);
    eng.ctx_limit = 4096;

    // a malformed message is not called too long
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":5}]}", NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0);
    CHECK(strstr(wire, "invalid_body") != NULL);
    CHECK(strstr(wire, "context_length_exceeded") == NULL);
}

// A whole reply cut by max_tokens between the two halves of "é" ends before it: the JSON stays valid UTF-8.
// A prompt of several API_CHUNK pieces: the pieces before the last of their range only feed positions (nothing
// draws their last token), the piece that ends the prompt still draws it, and the pieces after the first of a
// range go as continuations (ENGINE_RUN_CONT).
static void test_prefill_chunks(void) {
    static const uint32_t sc[] = {'O' + 1, 'K' + 1};
    eng.ctx_limit = 4096;
    char body[2400];
    char xs[1100];
    memset(xs, 'x', sizeof(xs) - 1);
    xs[sizeof(xs) - 1] = 0;
    snprintf(body, sizeof(body), "{\"messages\":[{\"role\":\"user\",\"content\":\"%.*s\"}]}", 1000, xs);
    run_job(body, sc, 2);
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0);
    CHECK(strstr(wire, "\"content\":\"OK\"") != NULL);
    // 608 + 17 tokens (test_completion's count) in pieces of 256: 3 before the assistant's turn, then its one piece
    CHECK(npieces >= 4);
    CHECK(npieces <= 64);
    int sampled = 0, skipped = 0, cont = 0;
    for (int i = 0; i < npieces && i < 64; i++) {
        sampled += piece_sample[i];
        skipped += !piece_sample[i];
        cont += piece_cont[i];
    }
    CHECK(skipped >= 2);             // the pieces that no piece of the prompt follows kept sampling as before...
    CHECK(sampled >= 1 && piece_sample[npieces - 1] == 1);   // ...but the one ending the prompt still draws
    CHECK(sampled < npieces);        // (not every piece draws: the win this test is for)
    CHECK(cont >= 1);                // pieces after a range's first go as continuations
    CHECK(pos_errors == 0 && ctx_errors == 0);
}

static void test_cut_char(void) {
    static const uint32_t sc[] = {'a' + 1, 500, 501};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":2}", sc, 3);
    CHECK(strstr(wire, "\"content\":\"a\"") != NULL);
    CHECK(strchr(body_of(wire), '\xc3') == NULL);
    CHECK(strstr(wire, "\"completion_tokens\":2") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);

    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":3}", sc, 3);   // whole: kept
    CHECK(strstr(wire, "\"content\":\"a\xc3\xa9\"") != NULL);
}

// ---- reasoning -----------------------------------------------------------------------------------------------------
// The model reasons "ab", closes </think> itself, writes a blank line and answers "OK".
static const uint32_t think_sc[] = {'a' + 1, 'b' + 1, THINK_END, '\n' + 1, '\n' + 1, 'O' + 1, 'K' + 1};
#define THINK_SC_LEN 7

static void test_think_request(void) {
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0.2,"
            "\"chat_template_kwargs\":{\"enable_thinking\":true}}", think_sc, THINK_SC_LEN);
    CHECK(strstr(wire, "\"content\":\"OK\",\"reasoning_content\":\"ab\"") != NULL);
    // the messages (10, see test_completion), then <im_start> "assistant\n" <think> "\n" = 13
    CHECK(prompt_len_seen == 23 && prompt_last == '\n' + 1);
    CHECK(strstr(wire, "\"completion_tokens\":4,") != NULL);   // the answer's 2 and the reasoning's 2
    CHECK(strstr(wire, "\"reasoning_tokens\":2") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    CHECK(first_temp == THINK_T && last_temp > 0.19f && last_temp < 0.21f);   // reasons at THINK_T, answers at 0.2
    CHECK(close_fed == 0);   // closed by the model: no closing sentence

    // max_tokens counts the answer only
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1,\"think\":true}", think_sc,
            THINK_SC_LEN);
    CHECK(strstr(wire, "\"content\":\"O\",\"reasoning_content\":\"ab\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") != NULL);
}

// Who decides: the message's /think or /no_think, then the request, then the console (R3).
static void test_think_who(void) {
    think_on = 0;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi /think\"}]}", think_sc, THINK_SC_LEN);
    CHECK(prompt_len_seen == 23);   // " /think" is not in the prompt
    CHECK(strstr(wire, "\"reasoning_content\":\"ab\"") != NULL);

    think_on = 1;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", think_sc, THINK_SC_LEN);
    CHECK(prompt_len_seen == 23 && strstr(wire, "\"reasoning_content\":\"ab\"") != NULL);

    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi /no_think\"}]}", plain, 2);
    CHECK(prompt_len_seen == 27 && strstr(wire, "\"content\":\"OK\"}") != NULL);
    CHECK(strstr(wire, "reasoning") == NULL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"chat_template_kwargs\":{\"enable_thinking\":false}}",
            plain, 2);
    CHECK(prompt_len_seen == 27 && strstr(wire, "reasoning") == NULL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi /think\"}],\"reasoning_effort\":\"none\"}", think_sc,
            THINK_SC_LEN);
    CHECK(prompt_len_seen == 23);   // (the message's switch wins)
    think_on = 0;

    // an earlier message's switch is not this reply's
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"a /think\"},{\"role\":\"assistant\",\"content\":\"b\"},"
            "{\"role\":\"user\",\"content\":\"c\"}]}", plain, 2);
    CHECK(strstr(wire, "reasoning") == NULL);
}

static void test_think_stream(void) {
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"think\":true}", think_sc,
            THINK_SC_LEN);
    const char* ra = strstr(wire, "\"delta\":{\"reasoning_content\":\"a\"}");
    const char* rb = strstr(wire, "\"delta\":{\"reasoning_content\":\"b\"}");
    const char* co = strstr(wire, "\"delta\":{\"content\":\"O\"}");
    CHECK(ra && rb && co && ra < rb && rb < co);
    CHECK(strstr(wire, "\"content\":\"\\n\"") == NULL);   // the blank line after the reasoning is not sent
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") != NULL);
    CHECK(strstr(wire, "data: [DONE]\n\n") != NULL);
}

// The reasoning reaches its cap: Qwen's closing sentence and </think> are fed, and the answer follows.
static void test_think_cut(void) {
    static uint32_t sc[66];
    for (int i = 0; i < 65; i++) sc[i] = 'x' + 1;
    sc[65] = 'Y' + 1;
    think_cap = 64;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"think\":true}", sc, 66);
    think_cap = 1024;
    static char want[128];
    memcpy(want, "\"content\":\"Y\",\"reasoning_content\":\"", 36);
    memset(want + 36, 'x', 64);
    strcpy(want + 100, "\"");
    CHECK(strstr(wire, want) != NULL);   // the 64 tokens of the cap; the 65th is not written
    CHECK(close_fed == 1);
    CHECK(strstr(wire, "\"reasoning_tokens\":64") != NULL);
}

// Little room left in the context: the reply comes without reasoning rather than not at all.
static void test_think_room(void) {
    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    eng.ctx_limit = 150;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":10,\"think\":true}", plain, 2);
    eng.ctx_limit = 4096;
    CHECK(prompt_len_seen == 27 && strstr(wire, "\"content\":\"OK\"}") != NULL);
}

// Reasoning a client sends back inside an earlier assistant message is not read again.
static void test_think_history(void) {
    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"q\"},"
            "{\"role\":\"assistant\",\"content\":\"<think>\\nlong reasoning\\n</think>\\n\\nA\"},"
            "{\"role\":\"user\",\"content\":\"r\"}]}", plain, 2);
    // user "q" 9, assistant "A" 14, user "r" 9, the assistant's turn 17
    CHECK(prompt_len_seen == 49);
}

// ---- tools ---------------------------------------------------------------------------------------------------------
// The last prompt as text: one byte per id, the special ones as <S:offset from <|im_start|>> (0 = <|im_start|>).
static const char* prompt_text(int n) {
    static char out[1 << 15];
    size_t k = 0;
    for (int i = 0; i < n && k + 16 < sizeof(out); i++) {
        uint32_t t = api_ids[i];
        if (t >= IM_START) k += (size_t)snprintf(out + k, sizeof(out) - k, "<S:%u>", t - IM_START);
        else out[k++] = (char)(t - 1);
    }
    out[k] = 0;
    return out;
}

// A scripted reply: text (one id per byte), with "@" for <tool_call> and "#" for </tool_call>.
static uint32_t reply_sc[512];
static int reply_of(const char* s) {
    int n = 0;
    for (; *s && n < 512; s++) reply_sc[n++] = *s == '@' ? TOOL_CALL : *s == '#' ? TOOL_CALL_END : (uint8_t)*s + 1u;
    return n;
}

#define WEATHER_TOOL                                                                                            \
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather now\","   \
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"days\":{\"type\":\"integer\"}}," \
    "\"required\":[\"city\"]}}}]"
#define WEATHER_CALL "@\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n#"

static void test_tools(void) {
    int k = reply_of(WEATHER_CALL);
    run_job("{\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Weather?\"}],"
            WEATHER_TOOL "}", reply_sc, k);
    // the tools in the system message, as the chat template writes them, with the request's own system text after
    const char* p = prompt_text(prompt_len_seen);
    CHECK(strncmp(p, "<S:0>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
                     "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\"", 107) == 0);
    CHECK(strstr(p, "</IMPORTANT>\n\nBe brief.<S:1>\n<S:0>user\nWeather?<S:1>\n<S:0>assistant\n") != NULL);
    // the call, in OpenAI's form: integer arguments as numbers, content null
    char want[512];
    snprintf(want, sizeof(want), "\"content\":null,\"tool_calls\":[{\"id\":\"%s\",\"type\":\"function\",\"function\":"
             "{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Lima\\\",\\\"days\\\":3}\"}}]", call_id(1));
    CHECK(strstr(wire, want) != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"tool_calls\"") != NULL);
    char first_id[64];
    snprintf(first_id, sizeof(first_id), "%s", call_id(1));

    // streamed: the words before the call go out, the call's text does not, the call comes whole at the end
    k = reply_of("Checking.\n\n" WEATHER_CALL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL ",\"stream\":true}", reply_sc, k);
    CHECK(strstr(wire, "\"delta\":{\"content\":\"C\"}") != NULL);
    CHECK(strstr(wire, "function=") == NULL);
    CHECK(strstr(wire, "\"content\":\"\\n") == NULL);   // (the blank line before the call is not sent: as a whole reply)
    snprintf(want, sizeof(want), "\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"%s\",\"type\":\"function\","
             "\"function\":{\"name\":\"get_weather\"", call_id(1));
    CHECK(strstr(wire, want) != NULL);
    CHECK(strcmp(call_id(1), first_id) != 0 && strncmp(first_id, "call_", 5) == 0);   // (another reply, another id)
    CHECK(strstr(wire, "\"finish_reason\":\"tool_calls\"") != NULL && strstr(wire, "data: [DONE]") != NULL);

    // a reply without a call is a plain answer, even with tools
    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL "}", plain, 2);
    CHECK(strstr(wire, "\"content\":\"OK\"}") != NULL && strstr(wire, "\"finish_reason\":\"stop\"") != NULL);

    // tool_choice "none": no tools in the prompt
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL ",\"tool_choice\":\"none\"}", plain, 2);
    CHECK(prompt_len_seen == 27);
}

// The results of a call go back to the model as Qwen's template writes them, after the call itself.
static void test_tool_results(void) {
    static const uint32_t plain[] = {'1' + 1, '8' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Lima\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"18 C\"},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_2\",\"content\":\"sunny\"}]," WEATHER_TOOL "}", plain, 2);
    const char* p = prompt_text(prompt_len_seen);
    // (the mock's <think> and </think> are <|im_start|> + 2 and + 3)
    CHECK(strstr(p, "<S:0>user\nWeather?<S:1>\n<S:0>assistant\n<S:2>\n\n<S:3>\n\n<S:13>\n<function=get_weather>\n"
                    "<parameter=city>\nLima\n</parameter>\n</function>\n<S:14><S:1>\n"
                    "<S:0>user\n<S:21>\n18 C\n<S:22>\n<S:21>\nsunny\n<S:22><S:1>\n<S:0>assistant\n") != NULL);
    CHECK(strstr(wire, "\"content\":\"18\"") != NULL);
}

// tool_choice naming a function: the reply begins with its call, and the rest of the call is read with it.
static void test_tool_choice(void) {
    int k = reply_of("<parameter=city>\nCusco\n</parameter>\n</function>\n#");
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL ","
            "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}}", reply_sc, k);
    const char* p = prompt_text(prompt_len_seen);
    CHECK(strstr(p, "<S:0>assistant\n<S:2>\n\n<S:3>\n\n<S:13>\n<function=get_weather>\n") != NULL);
    CHECK(strstr(wire, "\"arguments\":\"{\\\"city\\\":\\\"Cusco\\\"}\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"tool_calls\"") != NULL);
}

// ---- what agent clients send and expect ------------------------------------------------------------------------------
// stream_options.include_usage: the stream ends with a chunk of usage (no choices) before [DONE].
static void test_usage(void) {
    static const uint32_t sc[] = {'O' + 1, 'K' + 1};
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,"
            "\"stream_options\":{\"include_usage\":true}}", sc, 2);
    const char* fin = strstr(wire, "\"finish_reason\":\"stop\"");
    const char* use = strstr(wire, "data: {\"id\":\"chatcmpl-");
    while (use && strstr(use + 1, "data: {\"id\":\"chatcmpl-")) use = strstr(use + 1, "data: {\"id\":\"chatcmpl-");
    const char* done = strstr(wire, "data: [DONE]\n\n");
    CHECK(fin && use && done && fin < use && use < done);   // (the last chunk)
    CHECK(use && strstr(use, "\"choices\":[],\"usage\":{\"prompt_tokens\":27,\"completion_tokens\":2,"
                             "\"total_tokens\":29,\"prompt_tokens_details\":{\"cached_tokens\":0}}}"
                             "\n\ndata: [DONE]") == strstr(use, "\"choices\""));
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}", sc, 2);
    CHECK(strstr(wire, "usage") == NULL);   // (not asked for)
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,"
            "\"stream_options\":{\"include_usage\":false}}", sc, 2);
    CHECK(strstr(wire, "\"usage\"") == NULL && strstr(wire, "data: [DONE]\n\n") != NULL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"think\":true,"
            "\"stream_options\":{\"include_usage\":true}}", think_sc, THINK_SC_LEN);
    CHECK(strstr(wire, "\"choices\":[],\"usage\":{\"prompt_tokens\":23,\"completion_tokens\":4,\"total_tokens\":27,"
                       "\"prompt_tokens_details\":{\"cached_tokens\":0},"
                       "\"completion_tokens_details\":{\"reasoning_tokens\":2}}}") != NULL);
}

// Without max_tokens the answer may use the rest of the context window: a long reply is not cut at 512 tokens.
static void test_default_max(void) {
    static uint32_t sc[700];
    for (int i = 0; i < 700; i++) sc[i] = 'a' + 1 + i % 26;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", sc, 700);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") && strstr(wire, "\"completion_tokens\":700,"));
    eng.ctx_limit = 100;   // up to the end of the context: 27 tokens of prompt, 71 of answer (and 2 to spare)
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", sc, 700);
    CHECK(strstr(wire, "\"finish_reason\":\"length\"") && strstr(wire, "\"completion_tokens\":71,"));
    // a prompt that leaves no room says so, with its size
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"0123456789012345678901234567890123456789012345678901234567"
            "89012345678901234567890123456789\"}]}", sc, 700);
    CHECK(strstr(wire, "context_length_exceeded") != NULL);
    CHECK(!strcmp(error_message(), "This model's maximum context length is 100 tokens. However, your messages take "
                                   "115 tokens. Please reduce the length of the messages."));
    eng.ctx_limit = 4096;

    // reasoning starts only with API_ANSWER_MIN left for the answer
    think_on = 1;
    eng.ctx_limit = 700;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", think_sc, THINK_SC_LEN);
    CHECK(prompt_len_seen == 27 && strstr(wire, "reasoning") == NULL);
    // with room for it: and when it ends early, the answer has what it did not use (625 tokens without that)
    static uint32_t long_think[705];
    memcpy(long_think, think_sc, 5 * sizeof(uint32_t));   // "ab", </think>, the blank line
    for (int i = 5; i < 705; i++) long_think[i] = 'z' + 1;
    eng.ctx_limit = 900;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", long_think, 705);
    CHECK(prompt_len_seen == 23 && strstr(wire, "\"reasoning_content\":\"ab\"") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"stop\"") && strstr(wire, "\"completion_tokens\":702,"));
    eng.ctx_limit = 4096;
    think_on = 0;
}

// Tools and messages that do not fit: the numbers, and the tools' share, without the words "tool" or "function".
static void test_tools_too_long(void) {
    int cleared = msgs_cleared;
    eng.ctx_limit = 400;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL ",\"max_tokens\":10}", NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0 && strstr(wire, "\"code\":\"context_length_exceeded\""));
    const char* m = error_message();
    CHECK(starts(m, "This model's maximum context length is 400 tokens. However, you requested "));
    CHECK(strstr(m, " in the messages, 10 in the completion). The schema sent with the request takes ") != NULL);
    CHECK(!has_word(m, "tool") && !has_word(m, "function"));
    eng.ctx_limit = 4096;
    CHECK(msgs_cleared == cleared && engine_calls == 0);
}

// What an agent client sends: a developer message, an assistant turn of calls without content, the results, tools
// and tool_choice "auto", streamed with usage.
static void test_agent_history(void) {
    int k = reply_of("Done: 18 C.");
    run_job("{\"model\":\"Qwen3.5-9B\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"messages\":["
            "{\"role\":\"developer\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Weather?\"},"
            "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_9\",\"type\":\"function\",\"function\":"
            "{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Lima\\\",\\\"days\\\":2}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"call_9\",\"content\":\"18 C\"}]," WEATHER_TOOL ",\"tool_choice\":\"auto\"}",
            reply_sc, k);
    const char* p = prompt_text(prompt_len_seen);
    CHECK(starts(p, "<S:0>system\n# Tools\n\n"));   // (the developer message goes with the tools)
    CHECK(strstr(p, "</IMPORTANT>\n\nBe brief.<S:1>\n<S:0>user\nWeather?<S:1>\n<S:0>assistant\n<S:2>\n\n<S:3>\n\n"
                    "<S:13>\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n<parameter=days>\n2\n"
                    "</parameter>\n</function>\n<S:14><S:1>\n<S:0>user\n<S:21>\n18 C\n<S:22><S:1>\n") != NULL);
    CHECK(strstr(wire, "\"delta\":{\"content\":\"D\"}") != NULL && strstr(wire, "\"finish_reason\":\"stop\""));
    CHECK(strstr(wire, "\"choices\":[],\"usage\":{\"prompt_tokens\":") != NULL && strstr(wire, "data: [DONE]"));

    // developer without tools: a system turn of its own
    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    run_job("{\"messages\":[{\"role\":\"developer\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Hi\"}]}",
            plain, 2);
    CHECK(starts(prompt_text(prompt_len_seen), "<S:0>system\nBe brief.<S:1>\n<S:0>user\nHi<S:1>\n"));

    // calls an assistant message cannot have: said apart from a malformed message
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\",\"tool_calls\":"
            "[{\"type\":\"function\",\"function\":{}}]},{\"role\":\"tool\",\"content\":\"x\"}]," WEATHER_TOOL "}", plain, 2);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0 && strstr(wire, "invalid_body"));
    CHECK(strstr(error_message(), "An assistant message's 'tool_calls' are malformed") != NULL);
}

// tool_choice "required": the reply begins with a call, and the model writes which function; parallel_tool_calls
// false keeps only the first of several calls.
static void test_tool_choice_more(void) {
    int k = reply_of("get_weather>\n<parameter=city>\nLima\n</parameter>\n</function>\n#");
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL ",\"tool_choice\":\"required\","
            "\"stream\":true}", reply_sc, k);
    CHECK(strstr(prompt_text(prompt_len_seen), "<S:0>assistant\n<S:2>\n\n<S:3>\n\n<S:13>\n<function=") != NULL);
    CHECK(strstr(wire, "\"delta\":{\"content\"") == NULL);   // (nothing of the call as text)
    CHECK(strstr(wire, "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Lima\\\"}\"}") != NULL);
    CHECK(strstr(wire, "\"finish_reason\":\"tool_calls\"") != NULL);

    k = reply_of(WEATHER_CALL "\n" WEATHER_CALL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL "}", reply_sc, k);
    CHECK(strstr(wire, call_id(2)) != NULL);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," WEATHER_TOOL ",\"parallel_tool_calls\":false}",
            reply_sc, k);
    CHECK(strstr(wire, call_id(1)) != NULL && strstr(wire, call_id(2)) == NULL);
}

// A big agent request: 100 tools, a long conversation and more JSON values than the first pool holds. The reply's
// call is read with the schemas (an integer argument as a number), with the request read again at the end.
static char agent_big[80000];
static void test_big_agent_request(void) {
    size_t n = (size_t)sprintf(agent_big, "{\"meta\":[0");
    for (int i = 0; i < 5000; i++) n += (size_t)sprintf(agent_big + n, ",0");
    n += (size_t)sprintf(agent_big + n, "],\"messages\":[");
    for (int i = 0; i < 200; i++)
        n += (size_t)sprintf(agent_big + n, "%s{\"role\":\"%s\",\"content\":\"m\"}", i ? "," : "", i % 2 ? "assistant" : "user");
    n += (size_t)sprintf(agent_big + n, ",{\"role\":\"user\",\"content\":\"go\"}],\"tools\":[");
    for (int i = 0; i < 100; i++)
        n += (size_t)sprintf(agent_big + n, "%s{\"type\":\"function\",\"function\":{\"name\":\"t%d\"%s}}", i ? "," : "", i,
                             i == 57 ? ",\"parameters\":{\"properties\":{\"n\":{\"type\":\"integer\"}}}" : "");
    sprintf(agent_big + n, "]}");
    int k = reply_of("@\n<function=t57>\n<parameter=n>\n42\n</parameter>\n</function>\n#");
    eng.ctx_limit = API_IDS;
    run_job(agent_big, reply_sc, k);
    eng.ctx_limit = 4096;
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0);
    CHECK(strstr(wire, "\"name\":\"t57\",\"arguments\":\"{\\\"n\\\":42}\"") != NULL);
    CHECK(prompt_len_seen > 5000 && strstr(wire, "\"finish_reason\":\"tool_calls\""));
}

// ---- the kept state of the prompt's beginning -------------------------------------------------------------------------
static void snap_room(int on) {   // room for the copy (the 9B: the dictation's memory; the 27B: a place for the park)
#ifdef GARLIC_27B
    eng.park_reach = on ? 3072 : 0;
#else
    eng.asr.ws_end = on ? 1 << 20 : 0;
#endif
}

static int cached_tokens_are(int n) {
    char expected[80];
    snprintf(expected, sizeof(expected), "\"prompt_tokens_details\":{\"cached_tokens\":%d}", n);
    return strstr(wire, expected) != NULL;
}

static void test_kept_state(void) {
    static const uint32_t plain[] = {'O' + 1, 'K' + 1};
    snap_room(1);
    api_snap_n = 0;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", plain, 2);
    CHECK(prompt_len_seen == 27 && saves == 1 && restores == 0);
    CHECK(api_snap_n == 21);   // the messages (10) and <im_start> "assistant\n" (11)
    CHECK(cached_tokens_are(0));

    // the same conversation, one turn longer: read from the copy on
    const char* longer = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"OK\"},"
                         "{\"role\":\"user\",\"content\":\"more\"}]}";
    run_job(longer, plain, 2);
    CHECK(restores == 1 && restored_at == 21);
    CHECK(prompt_len_seen == 54 - 21);   // (user "hi" 10, assistant "OK" 15, user "more" 12, the assistant's turn 17)
    CHECK(api_snap_n == 48 && saves == 1);
    CHECK(strstr(wire, "\"content\":\"OK\"") != NULL);
    CHECK(strstr(wire, "\"usage\":{\"prompt_tokens\":54,\"completion_tokens\":2,\"total_tokens\":56,"
                       "\"prompt_tokens_details\":{\"cached_tokens\":21}}") != NULL);

    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"OK\"},"
            "{\"role\":\"user\",\"content\":\"more\"}],\"stream\":true,\"think\":true,"
            "\"stream_options\":{\"include_usage\":true}}", think_sc, THINK_SC_LEN);
    CHECK(restores == 1 && restored_at == 48 && prompt_len_seen == 2);
    CHECK(strstr(wire, "\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":4,\"total_tokens\":54,"
                       "\"prompt_tokens_details\":{\"cached_tokens\":48},"
                       "\"completion_tokens_details\":{\"reasoning_tokens\":2}}}\n\ndata: [DONE]") != NULL);

    // another conversation: read from the start, and its own state kept
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"bye\"}]}", plain, 2);
    CHECK(restores == 0 && prompt_len_seen == 28 && api_snap_n == 22);

    // the chat used the model meanwhile (main.c sets api_snap_n to 0): read from the start
    api_snap_n = 0;
    run_job(longer, plain, 2);
    CHECK(restores == 0 && prompt_len_seen == 54);
    CHECK(cached_tokens_are(0));

    // tool results after the kept question: the snapshot advances so multi-tool loops stay incremental
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]," WEATHER_TOOL "}", plain, 2);
    int kept = api_snap_n;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},"
            "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
            "{\"role\":\"tool\",\"content\":\"18 C\"}]," WEATHER_TOOL "}", plain, 2);
    int kept2 = api_snap_n;
    CHECK(kept > 0 && restores == 1 && restored_at == kept && saves == 1 && kept2 > kept);
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},"
            "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
            "{\"role\":\"tool\",\"content\":\"18 C\"},"
            "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_2\",\"type\":\"function\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
            "{\"role\":\"tool\",\"content\":\"20 C\"}]," WEATHER_TOOL "}", plain, 2);
    CHECK(restores == 1 && restored_at == kept2 && saves == 1 && api_snap_n > kept2);

    snap_room(0);   // no room: nothing is kept
    api_snap_n = 0;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", plain, 2);
    CHECK(saves == 0 && api_snap_n == 0 && prompt_len_seen == 27);
}

// A request whose system message is sys_len bytes of fill, with the messages after it and the rest of the body
static const char* pin_body(char* b, size_t cap, int sys_len, char fill, const char* messages, const char* rest) {
    size_t n = (size_t)snprintf(b, cap, "{\"messages\":[{\"role\":\"system\",\"content\":\"");
    memset(b + n, fill, (size_t)sys_len);
    n += (size_t)sys_len;
    snprintf(b + n, cap - n, "\"},%s],\"temperature\":0,\"max_tokens\":24%s}", messages, rest);
    return b;
}

static void conv_remove_files(void) {
    char path[512];
    for (int s = 0; s < CONV_SLOTS_MAX; s++) {
        snprintf(path, sizeof(path), "%s%d.pt", conv_prefix, s), remove(path);
        snprintf(path, sizeof(path), "%s%d.kv", conv_prefix, s), remove(path);
        snprintf(path, sizeof(path), "%s%d.pt.tmp", conv_prefix, s), remove(path);
    }
    snprintf(path, sizeof(path), "%s.use", conv_prefix), remove(path);
    api_conv_state = 0, api_conv_n = 0;
}

static long conv_file(int slot, const char* ext) {
    char path[512];
    snprintf(path, sizeof(path), "%s%d.%s", conv_prefix, slot, ext);
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}
#ifndef GARLIC_27B
// ---- the 9B: the second kept state, where the instructions end (the engine's pin) ---------------------------------
// The reply's text of the last answer
static void reply_text(char* out, size_t cap) {
    const char* m = strstr(wire, "\"content\":\"");
    const char* e = m ? strchr(m + 11, '"') : NULL;
    out[0] = 0;
    if (m && e && (size_t)(e - m - 11) < cap) snprintf(out, cap, "%.*s", (int)(e - m - 11), m + 11);
}

static void pin_none(void) {   // nothing kept from the requests before
    api_snap_n = 0, api_pin_n = 0, eng.pin_n = 0;
}

static void test_pin(void) {
    static char b1[4096], b2[4096], b3[4096], bt[4096], r_pin[256], r_all[256], r_bad[256];
    const char* q1 = "{\"role\":\"user\",\"content\":\"the first task\"}";
    const char* q2 = "{\"role\":\"user\",\"content\":\"another task entirely\"}";
    const int S = 600 + 10;   // <im_start> "system\n" 600 bytes <im_end> "\n"
    snap_room(1);
    eng.pin_cap = 1 << 20;
    pin_none();
    model_on = 1;

    // the first request: the state after the instructions goes to the second place, the conversation's to the first
    run_job(pin_body(b1, sizeof(b1), 600, 's', q1, ""), NULL, 0);
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0);
    CHECK(pin_saves == 1 && api_pin_n == S && eng.pin_n == S && pin_loads == 0);
    CHECK(saves == 1 && restores == 0 && api_snap_n > S);
    int whole1 = prompt_len_seen;

    // another conversation with the same instructions: the first copy does not match, the reading begins at the
    // instructions' end, and this conversation's state is kept in its turn
    run_job(pin_body(b2, sizeof(b2), 600, 's', q2, ""), NULL, 0);
    reply_text(r_pin, sizeof(r_pin));
    int read_pin = prompt_len_seen, snap2 = api_snap_n;
    CHECK(pin_loads == 1 && restores == 0 && restored_at == S && pin_saves == 0 && eng.pin_n == S);
    CHECK(saves == 1 && snap2 > S);
    CHECK(cached_tokens_are(S));
    // the same request with nothing kept: the whole prompt read, the same reply
    pin_none();
    run_job(b2, NULL, 0);
    reply_text(r_all, sizeof(r_all));
    CHECK(pin_loads == 0 && restores == 0 && prompt_len_seen == read_pin + S);
    CHECK(r_all[0] && !strcmp(r_pin, r_all));
    CHECK(pin_saves == 1 && api_pin_n == S && api_snap_n == snap2);

    // that conversation goes on: its own copy is the one used, and the instructions' state stays
    snprintf(b3, sizeof(b3), "%s,{\"role\":\"assistant\",\"content\":\"done\"},"
             "{\"role\":\"user\",\"content\":\"and now?\"}", q2);
    run_job(pin_body(bt, sizeof(bt), 600, 's', b3, ""), NULL, 0);
    CHECK(restores == 1 && restored_at == snap2 && pin_loads == 0 && pin_saves == 0 && eng.pin_n == S);

    // back to the first conversation: from the instructions' end again
    run_job(b1, NULL, 0);
    CHECK(pin_loads == 1 && restored_at == S && prompt_len_seen == whole1 - S && pin_saves == 0);

    // (the test notices a second state that is not the one after the instructions: another reply)
    api_snap_n = 0;
    m_pin ^= 0x1234u;
    run_job(b2, NULL, 0);
    reply_text(r_bad, sizeof(r_bad));
    CHECK(pin_loads == 1 && strcmp(r_bad, r_all) != 0);
    m_pin ^= 0x1234u;

    // other instructions: read from the start (the engine drops the state: a write before it), and theirs kept
    run_job(pin_body(b3, sizeof(b3), 600, 't', q1, ""), NULL, 0);
    CHECK(pin_loads == 0 && restores == 0 && prompt_len_seen == whole1);
    CHECK(pin_saves == 1 && api_pin_n == S && eng.pin_n == S && api_pin_ids[10] == (uint32_t)'t' + 1);

    // the chat ran the model from the start meanwhile (main.c sets api_snap_n to 0; the engine drops its state)
    api_snap_n = 0;
    m_touch(&eng, 0, 1);
    run_job(b3, NULL, 0);
    CHECK(pin_loads == 0 && restores == 0 && prompt_len_seen == whole1 && pin_saves == 1 && api_pin_n == S);

    // dictation or the voice used the first copy's memory, not the model's cache: the instructions' state stands
    api_snap_n = 0;
    run_job(b3, NULL, 0);
    CHECK(pin_loads == 1 && restored_at == S && prompt_len_seen == whole1 - S);

    // instructions shorter than API_PIN_MIN: read from the start, and no second state for them
    run_job(pin_body(bt, sizeof(bt), API_PIN_MIN - 11, 'u', q1, ""), NULL, 0);
    CHECK(pin_loads == 0 && pin_saves == 0 && eng.pin_n == 0 && saves == 1);
    run_job(pin_body(bt, sizeof(bt), API_PIN_MIN - 10, 'u', q1, ""), NULL, 0);
    CHECK(pin_saves == 1 && api_pin_n == API_PIN_MIN);

    // with tools, the instructions are the message that holds them, with the request's system text
    const char* weather = "{\"role\":\"user\",\"content\":\"Weather?\"}";
    run_job(pin_body(bt, sizeof(bt), 600, 's', weather, "," WEATHER_TOOL), NULL, 0);
    int T = api_pin_n;
    CHECK(pin_saves == 1 && T > S && eng.pin_n == T && pin_loads == 0);
    run_job(pin_body(bt, sizeof(bt), 600, 's', q2, "," WEATHER_TOOL), NULL, 0);
    CHECK(pin_loads == 1 && restored_at == T && pin_saves == 0);
    // tool results at the prompt's end after the instructions' state: this conversation's state is kept too
    api_snap_n = 0;
    snprintf(b3, sizeof(b3), "%s,{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":"
             "\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},"
             "{\"role\":\"tool\",\"content\":\"18 C\"}", weather);
    run_job(pin_body(bt, sizeof(bt), 600, 's', b3, "," WEATHER_TOOL), NULL, 0);
    CHECK(pin_loads == 1 && restored_at == T && saves == 1 && api_snap_n > T);
    // the same system text without the tools is another message: read from the start
    run_job(pin_body(bt, sizeof(bt), 600, 's', q2, ""), NULL, 0);
    CHECK(pin_loads == 0 && restores == 0 && pin_saves == 1 && api_pin_n == S);

    // an engine error while the prompt is read: neither state is kept
    api_snap_n = 0;
    fail_engine_at = 2;
    run_job(b1, NULL, 0);
    fail_engine_at = -1;
    CHECK(strncmp(wire, "HTTP/1.1 500", 12) == 0 && api_pin_n == 0 && eng.pin_n == 0 && api_snap_n == 0);

    // the client leaves while the instructions are read: nothing is kept of a prompt half read
    run_job(pin_body(bt, sizeof(bt), 600, 'v', q1, ""), NULL, 0);   // (other instructions: from the start)
    CHECK(pin_saves == 1 && api_pin_n == S);
    pin_none();
    client_left = 1;
    run_job(b1, NULL, 0);
    client_left = 0;
    CHECK(pin_saves == 0 && api_pin_n == 0 && saves == 0);

    // no place for the second state (no second block of GPU memory): read and kept as ever
    eng.pin_cap = 0;
    pin_none();
    run_job(b1, NULL, 0);
    reply_text(r_pin, sizeof(r_pin));
    CHECK(pin_saves == 0 && pin_loads == 0 && api_pin_n == 0 && saves == 1 && prompt_len_seen == whole1);
    run_job(b2, NULL, 0);
    reply_text(r_bad, sizeof(r_bad));
    CHECK(pin_loads == 0 && restores == 0 && prompt_len_seen == read_pin + S && !strcmp(r_bad, r_all));

    model_on = 0;
    pin_none();
    snap_room(0);
}

// ---- the 9B: the conversation on the disk ---------------------------------------------------------------------------
static void conv_wipe(void) {   // no file, nothing in memory, the store not opened yet
    conv_remove_files();
    pin_none();
}
// The app closes and opens again: nothing of the model's memory is left, the files are
static void conv_restart(void) {
    pin_none();
    api_conv_state = 0, api_conv_n = 0;
    m_state = 0x77777777u;
    memset(m_kv, 0xAB, sizeof(m_kv));
    memset(m_ws, 0xCD, sizeof(m_ws));
}
static void conv_job(const char* body, char* reply, size_t cap) {   // a request, then what main.c does after it
    conv_loads = 0;
    run_job(body, NULL, 0);
    reply_text(reply, cap);
    api_conv_keep();
}
static void test_conv(void) {
    static char b1[4096], b1b[4096], b2[4096], b3[4096], hist[4096];
    static char r1[256], r1b[256], r2[256], r[256], want1b[256], want2[256];
    const char* q1 = "{\"role\":\"user\",\"content\":\"the first task\"}";
    const char* q2 = "{\"role\":\"user\",\"content\":\"another task entirely\"}";
    const int S = 600 + 10;   // (the instructions, as test_pin)
    eng.asr.ws_begin = (uint64_t)(uintptr_t)m_ws, eng.asr.ws_end = eng.asr.ws_begin + sizeof(m_ws);
    eng.pin_cap = 0;
    model_on = 1, conv_on = 1;
    api_conv_slots = 2, api_conv_quota = 64, api_conv_min = 64;
    conv_wipe();
    pin_body(b1, sizeof(b1), 600, 's', q1, "");
    snprintf(hist, sizeof(hist), "%s,{\"role\":\"assistant\",\"content\":\"done\"},"
             "{\"role\":\"user\",\"content\":\"and now?\"}", q1);
    pin_body(b1b, sizeof(b1b), 600, 's', hist, "");
    pin_body(b2, sizeof(b2), 600, 's', q2, "");

    // what each request answers with nothing kept anywhere (the whole prompt read)
    conv_on = 0;
    api_conv_state = 0;
    run_job(b1b, NULL, 0), reply_text(want1b, sizeof(want1b));
    pin_none();
    run_job(b2, NULL, 0), reply_text(want2, sizeof(want2));
    conv_on = 1;
    conv_wipe();

    // a first request: read whole, and its copy goes to the disk once it is answered
    conv_job(b1, r1, sizeof(r1));
    int whole1 = prompt_len_seen, kept1 = api_snap_n;
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0 && r1[0]);
    CHECK(saves == 1 && restores == 0 && conv_loads == 0 && kept1 > S);
    CHECK(api_conv.slot[0].used && api_conv.slot[0].n == (uint32_t)kept1 && !api_conv.slot[1].used);
    CHECK(conv_file(0, "pt") == 256 + 4 * kept1 + 4096 && conv_file(0, "kv") == 64 + 4 * kept1 + 16);
    // the same request again: the copy in memory serves it, and nothing is written again
    long pt0 = conv_file(0, "pt");
    conv_job(b1, r, sizeof(r));
    CHECK(restores == 1 && restored_at == kept1 && conv_loads == 0 && !strcmp(r, r1) && conv_file(0, "pt") == pt0);

    // the app starts again: the same request goes on from the disk, with the same reply
    conv_restart();
    conv_job(b1, r, sizeof(r));
    CHECK(conv_loads == 1 && restores == 1 && restored_at == kept1 && prompt_len_seen == whole1 - kept1);
    CHECK(!strcmp(r, r1) && api_snap_n == kept1);
    CHECK(cached_tokens_are(kept1));

    // the conversation goes on: from the copy in memory; the cache file grows by the new positions only
    conv_job(b1b, r1b, sizeof(r1b));
    int kept1b = api_snap_n, whole1b = prompt_len_seen + kept1;
    CHECK(restores == 1 && restored_at == kept1 && conv_loads == 0 && kept1b > kept1 && !strcmp(r1b, want1b));
    CHECK(api_conv.slot[0].n == (uint32_t)kept1b && !api_conv.slot[1].used);
    CHECK(conv_file(0, "kv") == 64 + 4 * kept1b + 32);

    // another conversation takes the model: read whole (nothing of it anywhere), kept in the second slot
    conv_job(b2, r2, sizeof(r2));
    int kept2 = api_snap_n;
    CHECK(conv_loads == 0 && restores == 0 && !strcmp(r2, want2));
    CHECK(api_conv.slot[1].used && api_conv.slot[1].n == (uint32_t)kept2 && api_conv.slot[0].n == (uint32_t)kept1b);
    // back to the first one: its copy in memory is gone, the disk has it
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1b && prompt_len_seen == whole1b - kept1b && !strcmp(r, want1b));
    // and to the second
    conv_job(b2, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept2 && !strcmp(r, want2));

    // the chat ran the model meanwhile (main.c: api_snap_n = 0; its tokens are in the cache's first positions)
    api_snap_n = 0;
    for (int i = 0; i < 200; i++) m_kv[i] = 9000u + (uint32_t)i;
    m_state = 0x1111u;
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1b && !strcmp(r, want1b));

    // (the test notices a cache or a state that is not the conversation's: another reply)
    conv_restart();
    conv_loads = 0;
    run_job(b1b, NULL, 0);
    CHECK(conv_loads == 1);
    conv_restart();
    api_conv_slots = 0;   // (nothing read from the disk, and the memory is not the conversation's: the whole prompt)
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 0 && restores == 0 && prompt_len_seen == whole1b && !strcmp(r, want1b));
    api_conv_slots = 2;

    // with the second state (the instructions' end): the disk is used when it reaches further, the second state
    // when the disk has nothing of the conversation
    eng.pin_cap = 1 << 20;
    conv_restart();
    snprintf(hist, sizeof(hist), "{\"role\":\"user\",\"content\":\"a third task, new\"}");
    pin_body(b3, sizeof(b3), 600, 's', hist, "");
    api_conv_min = 100000;   // (this one is not kept: too short to be worth it)
    conv_job(b3, r, sizeof(r));
    CHECK(conv_loads == 0 && pin_saves == 1 && eng.pin_n == S && api_conv.slot[0].used);
    CHECK(api_conv.slot[0].n == (uint32_t)kept1b && api_conv.slot[1].n == (uint32_t)kept2);   // (nothing new there)
    api_conv_min = 64;
    conv_job(b1b, r, sizeof(r));   // on the disk up to its last question: further than the instructions' end
    CHECK(conv_loads == 1 && pin_loads == 0 && restored_at == kept1b && !strcmp(r, want1b));
    CHECK(eng.pin_n == 0);         // (the cache's first positions were written: the engine dropped the second state)
    api_snap_n = 0;                // (the chat ran)
    api_conv_min = 100000;
    conv_job(b3, r, sizeof(r));    // read whole: the second state is made again
    CHECK(conv_loads == 0 && pin_saves == 1 && eng.pin_n == S);
    snprintf(hist, sizeof(hist), "{\"role\":\"user\",\"content\":\"a fourth one\"}");
    pin_body(b3, sizeof(b3), 600, 's', hist, "");
    conv_job(b3, r, sizeof(r));    // same instructions, a conversation the disk does not have: the second state
    CHECK(conv_loads == 0 && pin_loads == 1 && restored_at == S);
    api_conv_min = 64;
    eng.pin_cap = 0;
    pin_none();

    // a byte of the cache file changed: the request is answered from the whole prompt, rightly, the file is
    // removed, and the conversation is kept anew
    conv_restart();
    {
        char path[512];
        snprintf(path, sizeof(path), "%s0.kv", conv_prefix);
        FILE* f = fopen(path, "r+b");
        CHECK(f != NULL);
        if (f) {
            fseek(f, 64 + 12 + 300, SEEK_SET);
            int ch = fgetc(f);
            fseek(f, 64 + 12 + 300, SEEK_SET);
            fputc(ch ^ 1, f);
            fclose(f);
        }
    }
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 1 && prompt_len_seen == whole1b && !strcmp(r, want1b));   // (tried, then read from the start)
    CHECK(cached_tokens_are(0));
    CHECK(api_conv.slot[0].used && api_conv.slot[0].n == (uint32_t)kept1b);       // (kept again after the reply)
    conv_restart();
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1b && !strcmp(r, want1b));

    // the app starts again with other weights, or as another version: the files are removed, nothing of them is read
    for (int what = 0; what < 3; what++) {
        conv_restart();
        if (what == 0) m_model = 2;
        else if (what == 1) m_app = "1.22";
        else m_weights = 6;   // (the same index, size and time: weights trained again)
        conv_job(b1b, r, sizeof(r));
        CHECK(api_conv.removed >= 1 && conv_loads == 0 && restores == 0 && prompt_len_seen == whole1b);
        CHECK(!strcmp(r, want1b) && api_conv.slot[0].used + api_conv.slot[1].used == 1);   // (and kept for this one)
        conv_restart();
        conv_job(b1b, r, sizeof(r));
        CHECK(conv_loads == 1 && restored_at == kept1b && !strcmp(r, want1b));
        conv_job(b2, r, sizeof(r));   // (two conversations there again, for the next round)
    }
    m_model = 1, m_app = "1.21", m_weights = 5;

    // the weights file cannot be read to tell these weights from others: nothing kept, nothing read, nothing removed
    conv_restart();
    conv_job(b1b, r, sizeof(r));   // (kept anew for these weights: the files of the round before were of others)
    conv_job(b2, r, sizeof(r));
    CHECK(api_conv.slot[0].used && api_conv.slot[1].used);
    conv_restart();
    m_weights = 0;
    long w_pt0 = conv_file(0, "pt"), w_kv0 = conv_file(0, "kv");
    long w_pt1 = conv_file(1, "pt"), w_kv1 = conv_file(1, "kv");
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 0 && prompt_len_seen == whole1b && !strcmp(r, want1b));
    conv_job(b2, r, sizeof(r));
    CHECK(api_conv_state == -1 && conv_loads == 0 && !strcmp(r, want2));
    CHECK(w_pt0 == conv_file(0, "pt") && w_kv0 == conv_file(0, "kv") && w_pt1 == conv_file(1, "pt") &&
          w_kv1 == conv_file(1, "kv") && w_pt0 > 0 && w_pt1 > 0);
    m_weights = 5;
    conv_restart();
    conv_job(b1b, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1b && !strcmp(r, want1b));   // (the files were still there)

    // a conversation whose copy is as long as the one before it, token for token, is another copy: kept too
    conv_wipe();
    snprintf(hist, sizeof(hist), "{\"role\":\"user\",\"content\":\"the other task\"}");   // (as long as q1)
    pin_body(b3, sizeof(b3), 600, 's', hist, "");
    conv_job(b1, r, sizeof(r));
    conv_job(b3, r, sizeof(r));
    CHECK(api_snap_n == kept1 && api_conv.slot[0].n == (uint32_t)kept1 && api_conv.slot[1].n == (uint32_t)kept1);
    conv_restart();
    conv_job(b3, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1);
    // a conversation on the disk shorter than what is worth reading from it now: the prompt is read whole
    conv_restart();
    api_conv_min = kept1 + 1;
    conv_job(b1, r, sizeof(r));
    CHECK(conv_loads == 0 && restores == 0 && prompt_len_seen == whole1 && !strcmp(r, r1));
    api_conv_min = kept1;
    conv_restart();
    conv_job(b1, r, sizeof(r));
    CHECK(conv_loads == 1 && restored_at == kept1 && !strcmp(r, r1));
    api_conv_min = 64;

    // no room for the state in memory (the dictation's work memory is not there): nothing kept, nothing read
    conv_restart();
    eng.asr.ws_begin = eng.asr.ws_end = 0;
    conv_job(b1, r, sizeof(r));
    CHECK(conv_loads == 0 && saves == 0 && prompt_len_seen == whole1 && !strcmp(r, r1));

    conv_wipe();
    conv_on = 0, api_conv_state = 0, api_conv_min = 1024;
    model_on = 0;
    snap_room(0);
}

// The 9B's prompts at 64K: as long as the context the engine came up with
#if API_IDS >= 65536
static void test_64k(void) {
    static const uint32_t sc[] = {'O' + 1, 'K' + 1};
    eng.ctx_limit = 65536;
    run_job(long_body(60000, 0, 2), sc, 2);
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0);
    CHECK(prompt_len_seen == 60000 + 8 + 17);   // (the user's message and the assistant's turn, see test_long_prompt)
    CHECK(strstr(wire, "\"content\":\"OK\"") != NULL);
    run_job(long_body(API_IDS - API_TAIL - 10, 0, 2), sc, 2);   // the longest messages: they end API_TAIL before 64K
    CHECK(strncmp(wire, "HTTP/1.1 200 OK", 15) == 0 && prompt_len_seen == API_IDS - API_TAIL - 2 + 17);
    run_job(long_body(API_IDS - API_TAIL - 9, 0, 2), sc, 2);    // one token more
    CHECK(strstr(wire, "context_length_exceeded") != NULL && engine_calls == 0);
    // without the second block the context is 32K: the same request is refused, with its count
    eng.ctx_limit = 32768;
    run_job(long_body(60000, 0, 2), sc, 2);
    CHECK(strncmp(wire, "HTTP/1.1 400 Bad Request", 23) == 0 && engine_calls == 0);
    CHECK(strstr(error_message(), "maximum context length is 32768 tokens") != NULL);
    CHECK(strstr(error_message(), "60027 tokens (60025 in the messages, 2 in the completion)") != NULL);
    // a kept state past 32K: the next request of the conversation reads only its end
    eng.ctx_limit = 65536;
    snap_room(1);
    api_snap_n = 0;
    run_job(long_body(50000, 0, 2), sc, 2);
    CHECK(saves == 1 && api_snap_n == 50000 + 8 + 11);
    run_job(long_body(50000, 0, 3), sc, 2);   // (the same messages)
    CHECK(restores == 1 && restored_at == 50019 && prompt_len_seen == 6);
    snap_room(0);
    api_snap_n = 0;
    eng.ctx_limit = 4096;
}
#endif
#endif

#ifdef GARLIC_27B
// ---- the 27B: the kept state is the engine's parked state ----------------------------------------------------------
// What a run leaves that the next one reads: the model, the park, the API's ids and the seed.
typedef struct {
    uint32_t state, kv[32768], ring[M_RING][2], park_state, park_ring[M_RING][2], snap_ids[API_IDS];
    int park_n, snap_n, pin_n, api_pin_n;
    MockCopy pin;
    uint32_t pin_ids[API_IDS];
    uint64_t park_buf;
    uint32_t park_floor;
    unsigned seed;
} World;
static World w_before;
static void world_save(World* w) {
    w->state = m_state, w->park_state = m_park.state;
    memcpy(w->kv, m_kv, sizeof(m_kv));
    memcpy(w->ring, m_ring, sizeof(m_ring));
    memcpy(w->park_ring, m_park.ring, sizeof(m_ring));
    memcpy(w->snap_ids, api_snap_ids, sizeof(api_snap_ids));
    w->park_n = eng.park_n, w->park_floor = eng.park_floor, w->snap_n = api_snap_n, w->seed = seed;
    w->pin = m_pin, w->pin_n = eng.pin_n, w->api_pin_n = api_pin_n;
    memcpy(w->pin_ids, api_pin_ids, sizeof(api_pin_ids));
    w->park_buf = eng.park_buf;
}
static void world_load(const World* w) {
    m_state = w->state, m_park.state = w->park_state;
    memcpy(m_kv, w->kv, sizeof(m_kv));
    memcpy(m_ring, w->ring, sizeof(m_ring));
    memcpy(m_park.ring, w->park_ring, sizeof(m_ring));
    memcpy(api_snap_ids, w->snap_ids, sizeof(api_snap_ids));
    eng.park_n = w->park_n, eng.park_floor = w->park_floor, api_snap_n = w->snap_n, seed = w->seed;
    m_pin = w->pin, eng.pin_n = w->pin_n, api_pin_n = w->api_pin_n;
    memcpy(api_pin_ids, w->pin_ids, sizeof(api_pin_ids));
    eng.park_buf = w->park_buf;
}

// The response body without the per-run ids, time and cached prefix length.
static void answer_of(const char* w, char* out, size_t cap) {
    const char* body = strstr(w, "\r\n\r\n");
    const char cached_field[] = "\"cached_tokens\":";
    size_t n = 0;
    for (const char* p = body ? body + 4 : w; *p && n + 1 < cap;) {
        if (!strncmp(p, "chatcmpl-", 9)) {
            while (*p && *p != '"') p++;
        } else if (!strncmp(p, "\"created\":", 10)) {
            p += 10;
            while (*p >= '0' && *p <= '9') p++;
        } else if (!strncmp(p, cached_field, sizeof(cached_field) - 1)) {
            p += sizeof(cached_field) - 1;
            while (*p >= '0' && *p <= '9') p++;
        } else {
            out[n++] = *p++;
        }
    }
    out[n] = 0;
}

static char ans_whole[1 << 16], ans_kept[1 << 16];
static int whole_len, kept_read;   // the prompt's tokens read without the copy, and with it

// The request run from the kept state and reading its whole prompt, from the same point: 1 if the answers are the
// same (and a whole 200 reply). After it, the world is the kept run's. *at: where the kept run read from (-1: 0).
static int kept_vs_whole(const char* body, int* at) {
    world_save(&w_before);
    api_snap_n = 0;
    api_pin_n = 0;
    run_job(body, NULL, 0);
    int whole_ok = !strncmp(wire, "HTTP/1.1 200 OK", 15) && cached_tokens_are(0);
    answer_of(wire, ans_whole, sizeof(ans_whole));
    whole_len = prompt_len_seen;
    world_load(&w_before);
    run_job(body, NULL, 0);
    answer_of(wire, ans_kept, sizeof(ans_kept));
    kept_read = prompt_len_seen;
    *at = restores || pin_loads ? restored_at : -1;
    return whole_ok && !strncmp(wire, "HTTP/1.1 200 OK", 15) && cached_tokens_are(*at > 0 ? *at : 0) &&
           !strcmp(ans_whole, ans_kept);
}

// main.c's chat between two requests: a conversation from position 0. start_turn sets api_snap_n to 0 first; with
// zero 0 it does not, and only the engine can tell that the park is gone.
static void chat_turn(int zero) {
    if (zero) api_snap_n = 0;
    engine_reset(&eng);
    m_touch(&eng, 0, 40);
    for (int i = 0; i < 40; i++) m_feed('c' + 1 + i % 3, i);
}

#define T27_SYS "{\"role\":\"system\",\"content\":\"You are a careful assistant. Answer briefly.\"}"
#define T27_Q1 "{\"role\":\"user\",\"content\":\"What is a delta rule?\"}"
#define T27_A1 "{\"role\":\"assistant\",\"content\":\"An update of a state by an error.\"}"
#define T27_Q2 "{\"role\":\"user\",\"content\":\"And a ring of keys?\"}"
#define T27_A2 "{\"role\":\"assistant\",\"content\":\"The last positions only, written in turn.\"}"
#define T27_Q3 "{\"role\":\"user\",\"content\":\"Thanks.\"}"

static void t27_begin(void) {
    model_on = 1, park_rings_off = 0;
    snap_room(1);
    engine_reset(&eng);
    api_snap_n = 0, eng.park_n = 0;
    api_pin_n = 0, eng.pin_n = 0, eng.pin_cap = 0;
}

static void test27_pin(void) {
    t27_begin();
    eng.pin_cap = sizeof(m_pin);
    char first[4096], second[4096], mismatch[4096], q1[160];
    snprintf(q1, sizeof(q1), "{\"role\":\"user\",\"content\":\"%0*d\"}", M_RING * 2, 1);
    pin_body(first, sizeof(first), 600, 's', q1, "," WEATHER_TOOL);
    pin_body(second, sizeof(second), 600, 's', T27_Q2, "," WEATHER_TOOL);
    pin_body(mismatch, sizeof(mismatch), 600, 't', T27_Q2, "," WEATHER_TOOL);

    int at;
    CHECK(kept_vs_whole(first, &at) && at == -1 && pin_saves == 1 && saves == 1);
    int prefix = eng.pin_n, first_park = eng.park_n;
    CHECK(prefix == api_sys_end && prefix > 610 && api_pin_n == prefix && first_park > prefix + M_RING);
    CHECK(kept_vs_whole(first, &at) && at == first_park && pin_loads == 0 && eng.pin_n == prefix);

    CHECK(kept_vs_whole(second, &at) && at == prefix && pin_loads == 1 && pin_saves == 0 && restores == 0);
    CHECK(kept_read == whole_len - prefix && eng.park_n == api_snap_n && eng.park_n > prefix && eng.pin_n == prefix);
    m_touch(&eng, (int)eng.park_floor, 1);
    CHECK(eng.park_n == 0 && eng.pin_n == prefix);
    CHECK(kept_vs_whole(first, &at) && at == prefix && pin_loads == 1 && saves == 1);

    chat_turn(0);
    CHECK(eng.pin_n == 0 && api_pin_n == prefix);
    CHECK(kept_vs_whole(second, &at) && at == -1 && pin_loads == 0 && pin_saves == 1);
    CHECK(kept_vs_whole(mismatch, &at) && at == -1 && pin_loads == 0 && pin_saves == 1);
    t27_begin();
}

// The same request again; then the conversation one turn longer, twice: each read from where the last one's question
// was kept, with the same answer as reading it whole.
static void test27_repeat_extend(const char* extra) {
    t27_begin();
    static char b[4096];
    int at;
    snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS "," T27_Q1 "],\"max_tokens\":30%s}", extra);
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 1);
    int head1 = api_snap_n, n1 = whole_len;
    CHECK(head1 > 0 && eng.park_n == head1);
    CHECK(kept_vs_whole(b, &at) && at == head1 && kept_read == n1 - head1 && saves == 0);   // only the turn's start
    snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS "," T27_Q1 "," T27_A1 "," T27_Q2 "],\"max_tokens\":30%s}", extra);
    CHECK(kept_vs_whole(b, &at) && at == head1 && kept_read == whole_len - head1 && saves == 1);
    int head2 = api_snap_n;
    CHECK(head2 > head1 && eng.park_n == head2);
    snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS "," T27_Q1 "," T27_A1 "," T27_Q2 "," T27_A2 "," T27_Q3
             "],\"max_tokens\":30%s}", extra);
    CHECK(kept_vs_whole(b, &at) && at == head2 && api_snap_n > head2);
    // another conversation: read from the start, its own state kept
    snprintf(b, sizeof(b), "{\"messages\":[" T27_Q2 "],\"max_tokens\":30%s}", extra);
    CHECK(kept_vs_whole(b, &at) && at == -1 && kept_read == whole_len && saves == 1 && api_snap_n > 0);
}

// An agent's run of tool calls: every request after the question goes on from the question's state (the next one
// begins the same way); a new question after the run is read from it too, and kept in its place.
static void test27_tools(void) {
    t27_begin();
    static const char* q = "{\"role\":\"user\",\"content\":\"Weather in Lima?\"}";
    static const char* call1 = "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":"
                               "\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":"
                               "\\\"Lima\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"18 C\"}";
    static const char* call2 = "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_2\",\"type\":"
                               "\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":"
                               "\\\"Cusco\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_2\",\"content\":\"9 C\"}";
    static char b[8192];
    int at;
    snprintf(b, sizeof(b), "{\"messages\":[%s]," WEATHER_TOOL ",\"max_tokens\":30}", q);
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 1);
    int head_q = api_snap_n;
    snprintf(b, sizeof(b), "{\"messages\":[%s,%s]," WEATHER_TOOL ",\"max_tokens\":30}", q, call1);
    CHECK(kept_vs_whole(b, &at) && at == head_q && saves == 1 && api_snap_n > head_q);
    int head_t1 = api_snap_n;
    snprintf(b, sizeof(b), "{\"messages\":[%s,%s,%s]," WEATHER_TOOL ",\"max_tokens\":30}", q, call1, call2);
    CHECK(kept_vs_whole(b, &at) && at == head_t1 && saves == 1 && api_snap_n > head_t1);
    snprintf(b, sizeof(b), "{\"messages\":[%s,%s,%s,{\"role\":\"assistant\",\"content\":\"18 C and 9 C.\"},"
             "{\"role\":\"user\",\"content\":\"And Arequipa?\"}]," WEATHER_TOOL ",\"max_tokens\":30}", q, call1, call2);
    CHECK(kept_vs_whole(b, &at) && saves == 1 && api_snap_n > head_q);
}

static void conv27_restart(void) {
    api_snap_n = eng.park_n = 0;
    eng.park_buf = 0;
    api_conv_state = api_conv_n = conv_loads = 0;
    m_state = 0x77777777u;
    memset(m_kv, 0xAB, sizeof(m_kv));
    memset(m_ring, 0xCD, sizeof(m_ring));
    memset(&m_park, 0xEF, sizeof(m_park));
}

static void conv27_check(const char* body, const char* want, int whole, int at, int loads) {
    conv_loads = 0;
    run_job(body, NULL, 0);
    answer_of(wire, ans_kept, sizeof(ans_kept));
    CHECK(!strncmp(wire, "HTTP/1.1 200 OK", 15) && !strcmp(want, ans_kept));
    CHECK(conv_loads == loads && cached_tokens_are(at) && prompt_len_seen == whole - at);
    CHECK(at ? restores == 1 && restored_at == at : restores == 0);
    api_conv_keep();
}

static void test27_conv(void) {
    static char body[3][3][4096], want[3][3][4096];
    int whole[3][3], head[3];
    t27_begin();
    conv_remove_files();
    api_conv_slots = 3, api_conv_quota = 64, api_conv_reserve = 0, api_conv_min = 64;
    for (int i = 0; i < 3; i++) {
        char question[128], result[512];
        snprintf(question, sizeof(question), "{\"role\":\"user\",\"content\":\"Weather in city %d?\"}", i);
        snprintf(result, sizeof(result),
                 ",{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_%d\",\"type\":\"function\","
                 "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"%d\\\"}\"}}]},"
                 "{\"role\":\"tool\",\"tool_call_id\":\"call_%d\",\"content\":\"%d C\"}", i, i, i, 20 + i);
        for (int t = 0; t < 3; t++) {
            snprintf(body[i][t], sizeof(body[i][t]), "{\"messages\":[%s,%s%s%s]," WEATHER_TOOL
                     ",\"temperature\":0.7,\"seed\":77,\"max_tokens\":20}", T27_SYS, question, t ? result : "",
                     t == 2 ? "," T27_A1 "," T27_Q2 : "");
            api_snap_n = 0;
            run_job(body[i][t], NULL, 0);
            CHECK(!strncmp(wire, "HTTP/1.1 200 OK", 15) && cached_tokens_are(0));
            answer_of(wire, want[i][t], sizeof(want[i][t]));
            whole[i][t] = prompt_len_seen;
        }
    }
    conv_on = 1;
    conv27_restart();
    for (int i = 0; i < 3; i++) {
        conv27_check(body[i][0], want[i][0], whole[i][0], 0, 0);
        head[i] = api_snap_n;
        CHECK(head[i] >= api_conv_min && api_conv.slot[i].n == (uint32_t)head[i]);
        CHECK(conv_file(i, "pt") == (long)(256 + 4 * head[i] + sizeof(m_park)));
    }
    conv27_restart();
    for (int i = 0; i < 3; i++) {
        conv27_check(body[i][1], want[i][1], whole[i][1], head[i], 1);
        CHECK(saves == 1 && api_snap_n > head[i] && eng.park_buf && eng.park_n == api_snap_n);
    }
    for (int i = 0; i < 3; i++) {
        conv27_check(body[i][2], want[i][2], whole[i][2], 0, 0);
        CHECK(saves == 1 && api_snap_n > head[i] && api_conv.slot[i].n == (uint32_t)api_snap_n);
        head[i] = api_snap_n;
    }
    conv27_restart();
    for (int i = 2; i >= 0; i--)
        conv27_check(body[i][2], want[i][2], whole[i][2], head[i], 1);

    conv27_restart();
    eng.park_reach = (uint32_t)head[0] - 1;
    conv27_check(body[0][2], want[0][2], whole[0][2], 0, 0);
    CHECK(saves == 0 && !eng.park_n);
    snap_room(0);
    conv27_check(body[0][2], want[0][2], whole[0][2], 0, 0);
    snap_room(1);

    conv27_restart();
    eng.a27_state = 2;
    conv27_check(body[0][2], want[0][2], whole[0][2], 0, 0);
    eng.a27_state = 0, eng.a27_head = 1;
    conv27_check(body[0][2], want[0][2], whole[0][2], 0, 0);
    eng.a27_head = 0;
    CHECK(api_conv_state == 0 && saves == 0 && !eng.park_n);

    char path[512];
    snprintf(path, sizeof(path), "%s0.pt", conv_prefix);
    FILE* pt = fopen(path, "r+b");
    CHECK(pt != NULL);
    if (pt) {
        CHECK(fseek(pt, -1, SEEK_END) == 0);
        int byte = fgetc(pt);
        CHECK(byte != EOF && fseek(pt, -1, SEEK_END) == 0 && fputc(byte ^ 1, pt) != EOF);
        fclose(pt);
    }
    conv27_restart();
    conv27_check(body[0][2], want[0][2], whole[0][2], 0, 1);
    conv27_restart();
    conv27_check(body[0][2], want[0][2], whole[0][2], head[0], 1);
    conv27_restart();
    conv_remove_files();
    conv_on = 0;
    api_conv_slots = 2, api_conv_quota = 768, api_conv_reserve = 1024, api_conv_min = 1024;
}

// The park's floor: a reply that writes past it drops the copy (the next request reads its prompt whole); a prompt
// that passes it keeps nothing. The answers are the same as reading whole, only slower.
static void test27_floor(void) {
    t27_begin();
    static char b[8192];
    int at;
    snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS "," T27_Q1 "],\"max_tokens\":30}");
    CHECK(kept_vs_whole(b, &at) && saves == 1);
    int head1 = api_snap_n;
    t27_begin();
    eng.park_reach = (uint32_t)head1 + 8;   // the floor just past the prompt's beginning: the reply reaches it
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 1 && api_snap_n == 0 && eng.park_n == 0);
    snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS "," T27_Q1 "," T27_A1 "," T27_Q2 "],\"max_tokens\":30}");
    CHECK(kept_vs_whole(b, &at) && at == -1 && kept_read == whole_len);   // read whole: the copy was overwritten
    CHECK(saves == 0 && api_snap_n == 0);   // (and this prompt's beginning is past the floor: nothing kept)
    // a long prompt past the floor, its next turn: read whole, the same answers
    eng.park_reach = 200;
    static char longq[1200];
    memset(longq, 'x', 700);
    longq[700] = 0;
    snprintf(b, sizeof(b), "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],\"max_tokens\":20}", longq);
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 0 && api_snap_n == 0);
    snprintf(b, sizeof(b), "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}," T27_A1 "," T27_Q2
             "],\"max_tokens\":20}", longq);
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 0);
    // the floor exactly at the prompt's beginning: kept, then dropped by the turn's own start
    snprintf(b, sizeof(b), "{\"messages\":[" T27_Q1 "],\"max_tokens\":20}");
    eng.park_reach = 3072;
    CHECK(kept_vs_whole(b, &at) && saves == 1);
    int head = api_snap_n;
    t27_begin();
    eng.park_reach = (uint32_t)head;
    CHECK(kept_vs_whole(b, &at) && at == -1 && saves == 1 && eng.park_n == 0 && api_snap_n == 0);
    snap_room(1);
}

// The chat between two requests: the copy is not used (main.c says so, or the engine has dropped it), the answers
// stay the same; the system prompt's state saved meanwhile takes the park's place.
static void test27_chat(void) {
    static char b1[4096], b2[4096];
    int at;
    snprintf(b1, sizeof(b1), "{\"messages\":[" T27_SYS "," T27_Q1 "],\"max_tokens\":30}");
    snprintf(b2, sizeof(b2), "{\"messages\":[" T27_SYS "," T27_Q1 "," T27_A1 "," T27_Q2 "],\"max_tokens\":30}");
    for (int how = 0; how < 5; how++) {
        t27_begin();
        CHECK(kept_vs_whole(b1, &at) && saves == 1 && api_snap_n > 0);
        if (how == 0) chat_turn(1);                  // a chat turn (start_turn sets api_snap_n to 0)
        if (how == 1) chat_turn(0);                  // one that writes from 0 without saying so
        if (how == 2) eng.park_n = 0, m_park.state ^= 1;   // the system prompt's state saved (engine_snap_save)
        if (how == 3) {                              // "Pensar": the chat's reasoning parks its own state
            chat_turn(1);
            CHECK(engine_park_save(&eng, 30) == 0);
        }
        if (how == 4) {   // both without a word to the API: the park is another one now, for another place
            chat_turn(0);
            CHECK(engine_park_save(&eng, 30) == 0 && api_snap_n > 30);
        }
        CHECK(kept_vs_whole(b2, &at) && at == -1 && kept_read == whole_len && saves == 1);
        CHECK(kept_vs_whole(b2, &at) && at > 0);   // (and kept again)
        chat_turn(1);
        CHECK(kept_vs_whole(b1, &at) && at == -1);   // back to the API after the chat
    }
}

// A park without the rings (the 9B's copy) would not do: the window's keys that the reply overwrote are wrong after
// it. The mock model sees it, so the checks above would.
static void test27_rings_needed(void) {
    t27_begin();
    static char b[4096];
    int at, differ = 0;
    for (int i = 0; i < 6; i++) {
        snprintf(b, sizeof(b), "{\"messages\":[" T27_SYS ",{\"role\":\"user\",\"content\":\"Question %d?\"}],"
                 "\"max_tokens\":40}", i);
        api_snap_n = 0;
        park_rings_off = 0;
        kept_vs_whole(b, &at);
        park_rings_off = 1;
        differ += !kept_vs_whole(b, &at) && at > 0;
    }
    park_rings_off = 0;
    CHECK(differ > 0);
}
#endif

static void test_utf8(void) {
    CHECK(api_utf8_whole((const uint8_t*)"\xc3", 1) == 0);
    CHECK(api_utf8_whole((const uint8_t*)"a\xc3", 2) == 1);
    CHECK(api_utf8_whole((const uint8_t*)"\xc3\xa9", 2) == 2);
    CHECK(api_utf8_whole((const uint8_t*)"\xf0\x9f\x98", 3) == 0);
    CHECK(api_utf8_whole((const uint8_t*)"ab", 2) == 2);
}

// Every allocation of a request made to fail in turn: the client gets the whole reply, or an error with its status
// line ("HTTP/1.1 500", out of memory), or nothing; never a JSON cut short with 200, a reply to a prompt that lost
// some of its text, nor a valid request called malformed (400).
static void test_alloc_failures(void) {
    static const uint32_t sc[] = {'A' + 1, 'B' + 1, 'C' + 1};
    static const char* bodies[] = {
        "{\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Hi <tool_call> x\"}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}],\"tools\":[{\"type\":\"function\",\"function\":"
        "{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}],"
        "\"tool_choice\":\"required\"}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Two parts, \"},"
        "{\"type\":\"text\",\"text\":\"one text.\"}]},{\"role\":\"assistant\",\"content\":\"ok\"},"
        "{\"role\":\"user\",\"content\":\"again\"}],\"max_tokens\":3}"};
    int runs = 0, whole = 0, errors = 0, silent = 0, bad = 0;
    for (int b = 0; b < 3; b++) {
        fail_alloc_at = 0;
        run_job(bodies[b], sc, 3);
        CHECK(!strncmp(wire, "HTTP/1.1 200 OK", 15));
        uint32_t want_hash = prompt_hash;
        int want_len = prompt_len_seen;
        alloc_n = 0, fail_alloc_at = 1 << 30;
        run_job(bodies[b], sc, 3);
        int total = alloc_n;
        for (int at = 1; at <= total; at++) {
            alloc_n = 0, fail_alloc_at = at;
            run_job(bodies[b], sc, 3);
            fail_alloc_at = 0;
            const char* bd = body_of(wire);
            size_t bn = strlen(bd);
            runs++;
            if (!wire_n) silent++;
            else if (!strncmp(wire, "HTTP/1.1 200 OK", 15)) {
                int ok = bn && bd[bn - 1] == '}' && strstr(bd, "\"finish_reason\"") && prompt_hash == want_hash &&
                         prompt_len_seen == want_len;
                whole += ok, bad += !ok;
                if (!ok) printf("allocation %d of %d (request %d): cut reply %.120s\n", at, total, b, bd);
            } else if (!strncmp(wire, "HTTP/1.1 500", 12) && strstr(bd, "Out of memory")) {
                errors++;
            } else {
                bad++;
                printf("allocation %d of %d (request %d): %.160s\n", at, total, b, wire);
            }
            CHECK(pos == 0);
        }
    }
    CHECK(bad == 0 && runs > 30);
    printf("allocation failures: %d runs, %d whole replies, %d out-of-memory errors, %d with nothing sent\n", runs,
           whole, errors, silent);
}

#ifdef GARLIC_VISION
static void test_vision_api(void) {
    model_on = 0;
    // 1x1 PNG in base64 (valid PNG header + data)
    const char* png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    const uint32_t sc[] = {'o' + 1, 'k' + 1, IM_END};
    char body[1024];

    // 1) Vision not ready -> 400 vision_not_available
    eng.vis_ready = 0;
    snprintf(body, sizeof(body),
             "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"describe\"},"
             "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,%s\"}}]}]}",
             png_b64);
    run_job(body, sc, 3);
    CHECK(strstr(wire, "400 Bad Request") != NULL);
    CHECK(strstr(wire, "vision_not_available") != NULL);

    // 2) Vision ready -> encodes image, injects VISION_START + 6x IMAGE_PAD + VISION_END, registers engine_image
    eng.vis_ready = 1;
    vis_enc_calls = vis_img_calls = 0;
    run_job(body, sc, 3);
    CHECK(strstr(wire, "200 OK") != NULL);
    CHECK(strstr(wire, "\"content\":\"ok\"") != NULL);
    CHECK(vis_enc_calls == 1);
    CHECK(vis_img_calls == 1);
    CHECK(vis_last_lh == 2 && vis_last_lw == 3);
    CHECK(vis_last_slot0 > 0 && api_ids[vis_last_slot0 - 1] == ENGINE_VISION_START);
    CHECK(api_ids[vis_last_slot0] == ENGINE_IMAGE_PAD);
    CHECK(api_ids[vis_last_slot0 + 5] == ENGINE_IMAGE_PAD);
    CHECK(api_ids[vis_last_slot0 + 6] == ENGINE_VISION_END);

    // 3) Image-only message (no text part) works
    vis_enc_calls = vis_img_calls = 0;
    snprintf(body, sizeof(body),
             "{\"messages\":[{\"role\":\"user\",\"content\":["
             "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,%s\"}}]}]}",
             png_b64);
    run_job(body, sc, 3);
    CHECK(strstr(wire, "200 OK") != NULL);
    CHECK(vis_enc_calls == 1 && vis_img_calls == 1);

    // 4) Two images in one request
    vis_enc_calls = vis_img_calls = 0;
    snprintf(body, sizeof(body),
             "{\"messages\":[{\"role\":\"user\",\"content\":["
             "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,%s\"}},"
             "{\"type\":\"text\",\"text\":\"vs\"},"
             "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,%s\"}}]}]}",
             png_b64, png_b64);
    run_job(body, sc, 3);
    CHECK(strstr(wire, "200 OK") != NULL);
    CHECK(vis_enc_calls == 2 && vis_img_calls == 2);

    // 5) Subsequent text-only turn works cleanly without vision calls
    vis_enc_calls = vis_img_calls = 0;
    run_job("{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}", sc, 3);
    CHECK(strstr(wire, "200 OK") != NULL);
    CHECK(strstr(wire, "\"content\":\"ok\"") != NULL);
    CHECK(vis_enc_calls == 0 && vis_img_calls == 0);
}
#endif

int main(int argc, char** argv) {
    if (argc > 1) snprintf(conv_prefix, sizeof(conv_prefix), "%s/" TEST_CONV_NAME, argv[1]);
    test_utf8();
    for (spec_on = 0; spec_on <= 1; spec_on++) {
        test_completion();
        test_length();
        test_stream();
        test_errors();
        test_stream_error();
        test_client_gone();
        test_spec();
        test_stop();
        test_long_prompt();
        test_prefill_chunks();
        test_cut_char();
        test_think_request();
        test_think_who();
        test_think_stream();
        test_think_cut();
        test_think_room();
        test_think_history();
        test_tools();
        test_tool_results();
        test_tool_choice();
        test_usage();
        test_default_max();
        test_tools_too_long();
        test_agent_history();
        test_tool_choice_more();
        test_big_agent_request();
        test_kept_state();
#ifndef GARLIC_27B
        test_pin();
        test_conv();
#if API_IDS >= 65536
        test_64k();
#endif
#endif
#ifdef GARLIC_27B
        test27_pin();
        test27_repeat_extend("");
        test27_repeat_extend(",\"temperature\":0.8,\"seed\":7");   // (a seed: the same draws either way)
        test27_repeat_extend(",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"temperature\":0.6");
        test27_repeat_extend(",\"think\":true,\"temperature\":0.6");   // (reasoning, then the answer)
        test27_tools();
        test27_conv();
        test27_floor();
        test27_chat();
        test27_rings_needed();
        model_on = 0;
        snap_room(0);
#endif
#ifdef GARLIC_VISION
        test_vision_api();
#endif
        test_alloc_failures();
        CHECK(pos_errors == 0);           // every token went in at the position after the one before
        CHECK(ctx_errors == 0);           // and none past the context window
        CHECK(chat_begun == chat_ended);   // every request that took the screen gave it back
        CHECK(chat_replies <= chat_begun);
    }
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
