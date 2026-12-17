// The conversation on the disk (conv_disk.h): the files, their checksums, the quota and the order of writes that
// keeps a point of return whole whatever the moment the power goes.
//
// The order of writes, and what a cut leaves:
//   a turn more of a conversation already kept: (1) its new positions at the end of the cache file, synced; (2) the
//   new point of return under .pt.tmp, synced; (3) renamed over the old one. Cut in (1) or (2): the old point stands,
//   and it says how far the cache file counts, so the new pieces are not read. Cut in (3): the old or the new.
//   a conversation that takes a slot: (1) the slot's old files removed, the point of return first; (2) a new cache
//   file under a new number; (3) the point of return as above. Cut anywhere before (3) ends: no point of return, or
//   an old one whose number is not the cache file's; opening the store removes what is left.
// Nothing is ever changed in place inside a file that a standing point of return counts on.
#include "conv_disk.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>
#ifdef _WIN32   // (the PC tests)
#include <io.h>
#define os_fsync _commit
#define os_lseek _lseeki64
#define os_ftruncate(fd, n) _chsize_s(fd, n)
#else
#include <unistd.h>
#define os_fsync fsync
#define os_lseek lseek
#define os_ftruncate(fd, n) ftruncate(fd, (off_t)(n))
#if !defined(CONV_TEST)
#include <sys/statfs.h>
#endif
#endif
#ifndef O_BINARY
#define O_BINARY 0
#endif

#ifndef CONV_BUF
#define CONV_BUF (256u << 10)   // what goes to the disk passes through a buffer of this size
#endif
#define PT_MAGIC "GARLICPT"
#define KV_MAGIC "GARLICKV"

#ifdef CONV_TEST   // tests/conv_disk_test.c: the power goes off between any two calls that write, or inside one
static int conv_test_cut(int n);                 // how much of a call of n steps happens (n: all of it)
static int64_t conv_test_free(const char* dir);  // the disk's free bytes (-1: not known)
#endif

// ---- checksum (CRC-32, eight bytes a step) ------------------------------------------------------------------------
static uint32_t crc_t[8][256];

uint32_t conv_crc32(uint32_t crc, const void* p, size_t n) {
    const uint8_t* b = p;
    if (!crc_t[0][1]) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crc_t[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; i++)
            for (int t = 1; t < 8; t++) crc_t[t][i] = crc_t[0][crc_t[t - 1][i] & 255] ^ (crc_t[t - 1][i] >> 8);
    }
    crc = ~crc;
    for (; n >= 8; b += 8, n -= 8) {
        uint32_t lo, hi;
        memcpy(&lo, b, 4);
        memcpy(&hi, b + 4, 4);
        lo ^= crc;
        crc = crc_t[7][lo & 255] ^ crc_t[6][lo >> 8 & 255] ^ crc_t[5][lo >> 16 & 255] ^ crc_t[4][lo >> 24] ^
              crc_t[3][hi & 255] ^ crc_t[2][hi >> 8 & 255] ^ crc_t[1][hi >> 16 & 255] ^ crc_t[0][hi >> 24];
    }
    while (n--) crc = crc_t[0][(crc ^ *b++) & 255] ^ (crc >> 8);
    return ~crc;
}

// ---- the file calls -----------------------------------------------------------------------------------------------
static int cut(int n) {
#ifdef CONV_TEST
    return conv_test_cut(n);
#else
    return n;
#endif
}

static int os_create(const char* path, int trunc) {
    if (!cut(1)) return -1;
    return open(path, O_WRONLY | O_CREAT | O_BINARY | (trunc ? O_TRUNC : 0), 0666);
}

static int os_write(int fd, const void* p, size_t n) {   // all of it: 0, or -1
    const uint8_t* b = p;
    size_t ok = (size_t)cut((int)n);
    for (size_t at = 0; at < ok;) {
        int k = (int)write(fd, b + at, (unsigned)(ok - at));
        if (k <= 0) return -1;
        at += (size_t)k;
    }
    return ok == n ? 0 : -1;
}

static int os_read(int fd, void* p, size_t n) {   // all of it: 0, or -1
    uint8_t* b = p;
    for (size_t at = 0; at < n;) {
        int k = (int)read(fd, b + at, (unsigned)(n - at));
        if (k <= 0) return -1;
        at += (size_t)k;
    }
    return 0;
}

static int os_sync(int fd) { return cut(1) ? os_fsync(fd) : -1; }
static int os_unlink(const char* path) { return cut(1) ? unlink(path) : -1; }

static int os_rename(const char* from, const char* to) {
    if (!cut(1)) return -1;
#ifdef _WIN32
    remove(to);   // (the PC tests: Windows does not rename over a file)
#endif
    return rename(from, to);
}

// A file's size, -1 when there is none. Measured with lseek, as the rest of the app does: on the console stat() fills
// its struct in another layout than the toolchain's headers (measured: st_size came back wrong, so every conversation
// kept seemed cut short and was removed at the next start).
static int64_t os_size(const char* path) {
    int fd = open(path, O_RDONLY | O_BINARY);
    if (fd < 0) return -1;
    int64_t n = (int64_t)os_lseek(fd, 0, SEEK_END);
    close(fd);
    return n < 0 ? -1 : n;
}

// The free bytes of the disk the files are on, -1 when the system does not say
static int64_t os_free(const Conv* c) {
    char dir[sizeof(c->prefix)];
    snprintf(dir, sizeof(dir), "%s", c->prefix);
    char* slash = strrchr(dir, '/');
    if (slash && slash != dir) *slash = 0;
    else if (slash) slash[1] = 0;
    else snprintf(dir, sizeof(dir), ".");
#ifdef CONV_TEST
    return conv_test_free(dir);
#elif defined(_WIN32)
    return -1;
#else
    union {
        struct statfs s;
        uint8_t room[4096];
    } u;
    memset(&u, 0, sizeof(u));
    if (statfs(dir, &u.s) || !u.s.f_bsize || u.s.f_bavail < 0) return -1;
    return (int64_t)u.s.f_bavail * (int64_t)u.s.f_bsize;
#endif
}

// ---- through the buffer -------------------------------------------------------------------------------------------
typedef struct {
    int fd, err;
    uint8_t* buf;
    size_t n, at;    // writing: n bytes wait in buf. Reading: buf holds n bytes of the file, `at` of them taken
    uint32_t crc;    // of what went through since it was last set to 0
    volatile int* abort;
} Io;

static inline int conv_aborted(const Conv* c) { return c && c->abort && *c->abort; }

static int io_flush(Io* io) {
    if (io->abort && *io->abort) io->err = 1;
    if (io->n && !io->err && os_write(io->fd, io->buf, io->n)) io->err = 1;
    io->n = 0;
    return io->err;
}

static int io_put(void* v, void* addr, uint64_t bytes) {
    Io* io = v;
    const uint8_t* p = addr;
    while (bytes && !io->err) {
        if (io->abort && *io->abort) {
            io->err = 1;
            break;
        }
        size_t k = CONV_BUF - io->n < bytes ? CONV_BUF - io->n : (size_t)bytes;
        memcpy(io->buf + io->n, p, k);
        io->crc = conv_crc32(io->crc, io->buf + io->n, k);   // (of the copy: the cache's own memory is read once)
        io->n += k, p += k, bytes -= k;
        if (io->n == CONV_BUF) io_flush(io);
    }
    return io->err;
}

static int io_get(void* v, void* addr, uint64_t bytes) {
    Io* io = v;
    uint8_t* p = addr;
    while (bytes && !io->err) {
        if (io->at == io->n) {
            int k = (int)read(io->fd, io->buf, CONV_BUF);
            if (k <= 0) {
                io->err = 1;
                break;
            }
            io->n = (size_t)k, io->at = 0;
        }
        size_t k = io->n - io->at < bytes ? io->n - io->at : (size_t)bytes;
        io->crc = conv_crc32(io->crc, io->buf + io->at, k);
        memcpy(p, io->buf + io->at, k);
        io->at += k, p += k, bytes -= k;
    }
    return io->err;
}

// ---- the files ----------------------------------------------------------------------------------------------------
typedef struct {
    char magic[8];
    uint32_t format, head_bytes;
    ConvSig sig;
    uint64_t nonce, kv_bytes;   // the cache file it goes with, and how far that file counts
    uint32_t n, state_bytes, ids_crc, state_crc;
    uint8_t zero[100];
    uint32_t crc;               // of the bytes before it
} PtHead;                       // then the ids (n of 4 bytes), then the state
_Static_assert(sizeof(ConvSig) == 104, "ConvSig is 104 bytes on the disk");
_Static_assert(sizeof(PtHead) == 256, "the point of return's header is 256 bytes");

typedef struct {
    char magic[8];
    uint32_t format, per_pos;
    uint64_t nonce;
    uint8_t zero[36];
    uint32_t crc;
} KvHead;   // then the pieces: KvPiece, the cache of its positions, the CRC-32 of that
_Static_assert(sizeof(KvHead) == 64, "the cache file's header is 64 bytes");

typedef struct {
    uint32_t pos0, n, crc;   // crc: of pos0, n and the file's number
} KvPiece;
#define PIECE_EXTRA (sizeof(KvPiece) + 4)

static uint32_t piece_crc(uint32_t pos0, uint32_t n, uint64_t nonce) {
    uint32_t w[4] = {pos0, n, (uint32_t)nonce, (uint32_t)(nonce >> 32)};
    return conv_crc32(0, w, sizeof(w));
}

static void path_of(const Conv* c, int slot, const char* ext, char out[128]) {
    snprintf(out, 128, "%s%d.%s", c->prefix, slot, ext);
}

static void note(Conv* c, const char* fmt, uint64_t a, uint64_t b, uint64_t d) {
    snprintf(c->note, sizeof(c->note), fmt, (unsigned long long)a, (unsigned long long)b, (unsigned long long)d);
}

// The slot's point of return, its header checked: 0, -1 no such file, -2 not a whole header, -3 made with something
// else (another model, cache shape or version of the app)
static int pt_head(const Conv* c, int slot, PtHead* h) {
    char path[128];
    path_of(c, slot, "pt", path);
    int fd = open(path, O_RDONLY | O_BINARY);
    if (fd < 0) return -1;
    int bad = os_read(fd, h, sizeof(*h));
    close(fd);
    if (bad || memcmp(h->magic, PT_MAGIC, 8) || h->head_bytes != sizeof(*h) ||
        h->crc != conv_crc32(0, h, sizeof(*h) - 4))
        return -2;
    if (h->format != CONV_FORMAT || memcmp(&h->sig, &c->sig, sizeof(ConvSig))) return -3;
    return 0;
}

// Whether the slot's two files stand together (the header's numbers, not the data's checksums: those when it is read)
static int slot_stands(const Conv* c, int slot, PtHead* h) {
    char path[128];
    int r = pt_head(c, slot, h);
    if (r) return r;
    path_of(c, slot, "pt", path);
    if (!h->n || h->state_bytes != c->sig.state_bytes ||
        os_size(path) != (int64_t)(sizeof(*h) + 4ull * h->n + h->state_bytes))
        return -2;
    KvHead k;
    path_of(c, slot, "kv", path);
    int fd = open(path, O_RDONLY | O_BINARY);
    if (fd < 0) return -2;
    int bad = os_read(fd, &k, sizeof(k));
    close(fd);
    if (bad || memcmp(k.magic, KV_MAGIC, 8) || k.format != CONV_FORMAT || k.crc != conv_crc32(0, &k, sizeof(k) - 4) ||
        k.nonce != h->nonce || k.per_pos != c->sig.per_pos || os_size(path) < (int64_t)h->kv_bytes ||
        h->kv_bytes < sizeof(k) + (uint64_t)h->n * c->sig.per_pos)
        return -2;
    return 0;
}

static void slot_remove(Conv* c, int slot) {   // (the point of return first: without it the rest counts for nothing)
    char path[128];
    path_of(c, slot, "pt", path);
    os_unlink(path);
    path_of(c, slot, "kv", path);
    os_unlink(path);
    memset(&c->slot[slot], 0, sizeof(c->slot[slot]));
}

void conv_drop(Conv* c, int slot) {
    if (slot >= 0 && slot < CONV_SLOTS_MAX) slot_remove(c, slot);
}

uint64_t conv_bytes(const Conv* c) {
    uint64_t n = 0;
    for (int i = 0; i < CONV_SLOTS_MAX; i++) n += c->slot[i].used ? c->slot[i].bytes : 0;
    return n;
}

int64_t conv_free(const Conv* c) { return os_free(c); }

// ---- the order of use ---------------------------------------------------------------------------------------------
static void order_write(const Conv* c) {   // (not synced: if it is lost the slots count as used in their own order)
    char path[128], tmp[128], line[CONV_SLOTS_MAX];
    snprintf(path, sizeof(path), "%s.use", c->prefix);
    snprintf(tmp, sizeof(tmp), "%s.use.tmp", c->prefix);
    for (int i = 0; i < CONV_SLOTS_MAX; i++) line[i] = (char)('0' + c->order[i]);
    int fd = os_create(tmp, 1);
    if (fd < 0) return;
    int bad = os_write(fd, line, sizeof(line));
    close(fd);
    if (bad || os_rename(tmp, path)) os_unlink(tmp);
}

static void order_read(Conv* c) {
    char path[128], line[CONV_SLOTS_MAX];
    int n = 0, seen = 0;
    snprintf(path, sizeof(path), "%s.use", c->prefix);
    int fd = open(path, O_RDONLY | O_BINARY);
    int got = fd >= 0 ? (int)read(fd, line, sizeof(line)) : 0;
    if (fd >= 0) close(fd);
    for (int i = 0; i < got; i++) {
        int s = line[i] - '0';
        if (s >= 0 && s < CONV_SLOTS_MAX && !(seen >> s & 1)) c->order[n++] = (uint8_t)s, seen |= 1 << s;
    }
    for (int s = 0; s < CONV_SLOTS_MAX; s++)
        if (!(seen >> s & 1)) c->order[n++] = (uint8_t)s;
}

static void order_touch(Conv* c, int slot) {
    int at = 0;
    while (at < CONV_SLOTS_MAX - 1 && c->order[at] != slot) at++;
    if (!at) return;
    memmove(c->order + 1, c->order, (size_t)at);
    c->order[0] = (uint8_t)slot;
    order_write(c);
}

// The least recently used slot that holds a conversation and is not `except`; -1: none
static int order_last(const Conv* c, int except) {
    for (int k = CONV_SLOTS_MAX - 1; k >= 0; k--)
        if (c->order[k] != except && c->slot[c->order[k]].used) return c->order[k];
    return -1;
}

void conv_open(Conv* c, const char* prefix, int slots, uint64_t quota, uint64_t reserve, const ConvSig* sig) {
    memset(c, 0, sizeof(*c));
    snprintf(c->prefix, sizeof(c->prefix), "%s", prefix);
    c->slots = slots < 1 ? 1 : slots > CONV_SLOTS_MAX ? CONV_SLOTS_MAX : slots;
    c->quota = quota, c->reserve = reserve, c->sig = *sig;
    for (int s = 0; s < CONV_SLOTS_MAX; s++) {
        char pt[128], kv[128], tmp[128];
        PtHead h;
        path_of(c, s, "pt", pt);
        path_of(c, s, "kv", kv);
        path_of(c, s, "pt.tmp", tmp);
        if (os_size(tmp) >= 0) os_unlink(tmp), c->removed++;   // (a point of return the power cut short)
        if (s < c->slots && slot_stands(c, s, &h) == 0) {
            c->slot[s].used = 1, c->slot[s].n = h.n, c->slot[s].nonce = h.nonce, c->slot[s].kv_bytes = h.kv_bytes;
            c->slot[s].bytes = sizeof(h) + 4ull * h.n + h.state_bytes + h.kv_bytes;
            if (os_size(kv) > (int64_t)h.kv_bytes) {   // (pieces a cut left past the end: they count for nothing)
                int fd = os_create(kv, 0);
                if (fd >= 0) (void)os_ftruncate(fd, (int64_t)h.kv_bytes), close(fd);
            }
        } else if (os_size(pt) >= 0 || os_size(kv) >= 0) {
            // another model, cache shape or version; a pair half replaced; a slot past the number asked for
            slot_remove(c, s);
            c->removed++;
        }
    }
    order_read(c);
    for (int s; conv_bytes(c) > c->quota && (s = order_last(c, -1)) >= 0;) slot_remove(c, s);   // (a smaller quota)
}

// ---- finding, reading, keeping ------------------------------------------------------------------------------------
// Whether ids[0, n) begin with the ids of the slot's point of return: 1 or 0; -1 when the point cannot be read whole
// (the slot is removed)
static int ids_begin(Conv* c, int slot, const uint32_t* ids, uint32_t n) {
    PtHead h;
    uint32_t part[1024], crc = 0;
    char path[128];
    if (c->slot[slot].n > n) return 0;
    path_of(c, slot, "pt", path);
    int fd = pt_head(c, slot, &h) == 0 && h.n == c->slot[slot].n && h.nonce == c->slot[slot].nonce
                 ? open(path, O_RDONLY | O_BINARY) : -1;
    int r = fd >= 0 && os_lseek(fd, (int64_t)sizeof(h), SEEK_SET) == (int64_t)sizeof(h) ? 1 : -1;
    for (uint32_t at = 0; r == 1 && at < h.n;) {
        uint32_t k = h.n - at < 1024 ? h.n - at : 1024;
        if (os_read(fd, part, 4ull * k)) r = -1;
        else if (memcmp(part, ids + at, 4ull * k)) r = 0;
        crc = conv_crc32(crc, part, 4ull * k);
        at += k;
    }
    if (fd >= 0) close(fd);
    if (r == 1 && crc != h.ids_crc) r = -1;
    if (r < 0) slot_remove(c, slot);
    return r;
}

int conv_find(Conv* c, const uint32_t* ids, uint32_t n, uint32_t max, uint32_t* at) {
    int best = -1;
    *at = 0;
    for (int s = 0; s < c->slots; s++)
        if (c->slot[s].used && c->slot[s].n <= max && c->slot[s].n > *at && ids_begin(c, s, ids, n) == 1)
            best = s, *at = c->slot[s].n;
    return best;
}

int conv_load(Conv* c, int slot, void* state, ConvRunsFn runs, void* user) {
    PtHead h;
    char path[128];
    c->note[0] = 0;
    if (slot < 0 || slot >= c->slots || !c->slot[slot].used) return -1;
    uint8_t* buf = malloc(CONV_BUF);
    if (!buf) {
        note(c, "no memory to read the conversation kept on the disk", 0, 0, 0);
        return -1;
    }
    int ok = slot_stands(c, slot, &h) == 0 && h.n == c->slot[slot].n && h.nonce == c->slot[slot].nonce;
    // the state
    Io io = {.fd = -1, .buf = buf};
    if (ok) {
        path_of(c, slot, "pt", path);
        int64_t at = (int64_t)(sizeof(h) + 4ull * h.n);
        io.fd = open(path, O_RDONLY | O_BINARY);
        ok = io.fd >= 0 && os_lseek(io.fd, at, SEEK_SET) == at && !io_get(&io, state, h.state_bytes) &&
             io.crc == h.state_crc;
        if (io.fd >= 0) close(io.fd);
    }
    // the cache, piece by piece
    if (ok) {
        KvHead k;
        uint64_t done = sizeof(k);
        path_of(c, slot, "kv", path);
        io = (Io){.fd = open(path, O_RDONLY | O_BINARY), .buf = buf};
        ok = io.fd >= 0 && !io_get(&io, &k, sizeof(k));
        for (uint32_t pos = 0; ok && pos < h.n;) {
            KvPiece pc;
            uint32_t want;
            ok = !io_get(&io, &pc, sizeof(pc)) && pc.pos0 == pos && pc.n >= 1 && pc.n <= CONV_CHUNK &&
                 pc.n <= h.n - pos && pc.crc == piece_crc(pc.pos0, pc.n, h.nonce);
            if (!ok) break;
            io.crc = 0;
            ok = !runs(user, pos, pc.n, io_get, &io);
            uint32_t got = io.crc;
            ok = ok && !io_get(&io, &want, 4) && want == got;
            pos += pc.n, done += PIECE_EXTRA + (uint64_t)pc.n * c->sig.per_pos;
        }
        ok = ok && done == h.kv_bytes;
        if (io.fd >= 0) close(io.fd);
    }
    free(buf);
    if (!ok) {
        note(c, "the conversation kept on the disk (%llu tokens) does not read whole: removed", c->slot[slot].n, 0, 0);
        slot_remove(c, slot);
        return -1;
    }
    order_touch(c, slot);
    return 0;
}

static uint64_t new_nonce(const uint32_t* ids, uint32_t n) {
    static uint32_t count;
    uint64_t x = (uint64_t)time(NULL) * 0x9E3779B97F4A7C15ull ^ (uint64_t)conv_crc32(0, ids, 4ull * n) << 17 ^
                 (uint64_t)++count << 48 ^ (uint64_t)clock();
    return x ? x : 1;
}

int conv_save(Conv* c, const uint32_t* ids, uint32_t n, const void* state, ConvRunsFn runs, void* user) {
    c->note[0] = 0;
    if (!n) return -1;
    // the slot this conversation is in already: the furthest point the ids begin with
    int s = -1;
    for (int i = 0; i < c->slots; i++)
        if (c->slot[i].used && c->slot[i].n <= n && (s < 0 || c->slot[i].n > c->slot[s].n) &&
            ids_begin(c, i, ids, n) == 1)
            s = i;
    if (s >= 0 && c->slot[s].n == n) {
        order_touch(c, s);
        return 1;
    }
    uint32_t from = s >= 0 ? c->slot[s].n : 0;
    uint64_t pt_new = sizeof(PtHead) + 4ull * n + c->sig.state_bytes;
    uint64_t add = (uint64_t)(n - from) * c->sig.per_pos +
                   (uint64_t)((n - from + CONV_CHUNK - 1) / CONV_CHUNK) * PIECE_EXTRA;
    uint64_t kv_new = (s >= 0 ? c->slot[s].kv_bytes : sizeof(KvHead)) + add;
    if (pt_new + kv_new > c->quota) {
        note(c, "not kept on the disk: %llu tokens take %llu MiB, the quota is %llu MiB", n, (pt_new + kv_new) >> 20,
             c->quota >> 20);
        return -1;
    }
    // the slot it goes to, and the others that leave so that all of them stay within the quota
    int t = s, leave[CONV_SLOTS_MAX], n_leave = 0;
    for (int i = 0; t < 0 && i < c->slots; i++)
        if (!c->slot[i].used) t = i;
    if (t < 0) t = order_last(c, -1);
    uint64_t others = conv_bytes(c) - (c->slot[t].used ? c->slot[t].bytes : 0);
    uint64_t freed = s < 0 && c->slot[t].used ? c->slot[t].bytes : 0;
    for (int k = CONV_SLOTS_MAX - 1; k >= 0 && others + pt_new + kv_new > c->quota; k--) {
        int i = c->order[k];
        if (i == t || !c->slot[i].used) continue;
        leave[n_leave++] = i, others -= c->slot[i].bytes, freed += c->slot[i].bytes;
    }
    // room on the disk for what is written now (a new point of return lies beside the old one until it is renamed)
    uint64_t now = pt_new + (s >= 0 ? add : kv_new);
    int64_t room = os_free(c);
    if (room >= 0 && (uint64_t)room + freed < now + c->reserve) {
        note(c, "not kept on the disk: %llu MiB to write, %llu MiB free, %llu MiB must stay free", now >> 20,
             ((uint64_t)room + freed) >> 20, c->reserve >> 20);
        return -1;
    }
    uint8_t* buf = malloc(CONV_BUF);
    if (!buf) {
        note(c, "not kept on the disk: no memory for the buffer", 0, 0, 0);
        return -1;
    }
    if (conv_aborted(c)) {
        free(buf);
        return -2;
    }
    for (int i = 0; i < n_leave; i++) slot_remove(c, leave[i]);
    if (s < 0 && c->slot[t].used) slot_remove(c, t);

    char kv[128], pt[128], tmp[128];
    path_of(c, t, "kv", kv);
    path_of(c, t, "pt", pt);
    path_of(c, t, "pt.tmp", tmp);
    uint64_t nonce = s >= 0 ? c->slot[s].nonce : new_nonce(ids, n);
    // 1. the cache: its new positions at the end of the file (or a new file), synced
    Io io = {.fd = os_create(kv, s < 0), .buf = buf, .abort = c->abort};
    int ok = io.fd >= 0 && !conv_aborted(c);
    if (ok && s >= 0) {
        int64_t at = (int64_t)c->slot[s].kv_bytes;
        ok = os_lseek(io.fd, at, SEEK_SET) == at;
    } else if (ok) {
        KvHead k = {.format = CONV_FORMAT, .per_pos = c->sig.per_pos, .nonce = nonce};
        memcpy(k.magic, KV_MAGIC, 8);
        k.crc = conv_crc32(0, &k, sizeof(k) - 4);
        ok = !io_put(&io, &k, sizeof(k));
    }
    for (uint32_t pos = from; ok && !conv_aborted(c) && pos < n;) {
        uint32_t k = n - pos < CONV_CHUNK ? n - pos : CONV_CHUNK;
        KvPiece pc = {pos, k, piece_crc(pos, k, nonce)};
        ok = !io_put(&io, &pc, sizeof(pc));
        io.crc = 0;
        ok = ok && !runs(user, pos, k, io_put, &io);
        uint32_t crc = io.crc;
        ok = ok && !io_put(&io, &crc, 4);
        pos += k;
    }
    ok = ok && !conv_aborted(c) && !io_flush(&io);
    if (ok && s >= 0 && cut(1)) (void)os_ftruncate(io.fd, (int64_t)kv_new);   // (what an older cut left past the end)
    ok = ok && !conv_aborted(c) && !os_sync(io.fd);
    if (io.fd >= 0) close(io.fd);
    // 2. the point of return, whole under another name; 3. renamed over the old one
    if (ok && !conv_aborted(c)) {
        PtHead h = {.format = CONV_FORMAT, .head_bytes = sizeof(PtHead), .sig = c->sig, .nonce = nonce,
                    .kv_bytes = kv_new, .n = n, .state_bytes = c->sig.state_bytes};
        memcpy(h.magic, PT_MAGIC, 8);
        io = (Io){.fd = os_create(tmp, 1), .buf = buf, .abort = c->abort};
        ok = io.fd >= 0 && !io_put(&io, &h, sizeof(h));   // (its place: written again below, with the checksums)
        io.crc = 0;
        ok = ok && !io_put(&io, (void*)(uintptr_t)ids, 4ull * n);
        h.ids_crc = io.crc, io.crc = 0;
        ok = ok && !io_put(&io, (void*)(uintptr_t)state, h.state_bytes);
        h.state_crc = io.crc;
        h.crc = conv_crc32(0, &h, sizeof(h) - 4);
        ok = ok && !conv_aborted(c) && !io_flush(&io) && os_lseek(io.fd, 0, SEEK_SET) == 0 &&
             !os_write(io.fd, &h, sizeof(h)) && !conv_aborted(c) && !os_sync(io.fd);
        if (io.fd >= 0) close(io.fd);
        ok = ok && !conv_aborted(c) && !os_rename(tmp, pt);
    } else {
        ok = 0;
    }
    free(buf);
    if (!ok) {
        int aborted = conv_aborted(c);
        os_unlink(tmp);
        if (s < 0) os_unlink(kv);   // (a new slot: nothing of it stays. One that was added to stands as it was)
        if (aborted) return -2;
        note(c, "not kept on the disk: the %llu tokens could not be written", n, 0, 0);
        return -1;
    }
    c->slot[t] = (ConvSlot){.used = 1, .n = n, .nonce = nonce, .kv_bytes = kv_new, .bytes = pt_new + kv_new};
    order_touch(c, t);
    return 0;
}
