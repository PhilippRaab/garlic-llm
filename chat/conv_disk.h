// The conversation on the disk: the context a prompt left behind (the attention cache of its positions and the
// recurrent layers' state at one of them) kept in files, so that a later prompt that begins the same way goes on from
// there after the app starts again, or after another conversation took the model in between, instead of being read
// again from its first token.
//
// A few slots, each one conversation:
//   <prefix><slot>.pt   the point of return: a header, the token ids it stands for, the state. Always written whole
//                       under another name (.pt.tmp), synced, and renamed over the old one: at any moment the name
//                       holds a complete older point or a complete newer one.
//   <prefix><slot>.kv   the attention cache by position, in pieces with a checksum each. Only added to: a turn more of
//                       the same conversation writes its new positions at the end, and then a new point of return
//                       that says how far the file counts. What lies past that length (a write the power cut short)
//                       is never read.
//   <prefix>.use        the slots from the most recently used to the least.
// A point of return names the cache file it goes with (a number drawn for each new file), so a pair left half replaced
// is seen as such and removed. Every header carries what the files were made with (ConvSig: the model's index and
// weights, the cache's shape, the app's version): files of anything else are removed when the store is opened.
//
// Space: the files of all the slots together never pass the quota; the least recently used conversation leaves first.
// Nothing is written unless the disk keeps `reserve` bytes free after it. A conversation larger than the quota is not
// kept at all.
#ifndef GARLIC_CONV_DISK_H
#define GARLIC_CONV_DISK_H

#include <stddef.h>
#include <stdint.h>

// The files' format. One more whenever the files change, and also whenever the engine makes the cache's or the state's
// bytes another way under the same app version: older files are then removed instead of read.
#define CONV_FORMAT 1
#define CONV_SLOTS_MAX 4
#define CONV_CHUNK 1024   // positions per piece of the cache file

// What a kept conversation was made with. Compared whole: any difference and the files are thrown away.
typedef struct {
    uint32_t format;        // CONV_FORMAT
    uint32_t per_pos;       // bytes of attention cache per position
    uint32_t state_bytes;   // the recurrent layers' state and any windowed rings
    uint32_t idx_bytes;     // model.idx: its size and a hash of its bytes
    uint32_t kv_kbits, kv_vbits, n_kv, head_dim, n_layers, block, state_mode, zero;
    uint64_t idx_hash;
    uint64_t full_mask;
    uint64_t weights_bytes;   // the weights file: its size, the time it was written (0 in the app: engine_conv.inc),
    int64_t weights_time;     //   and a hash of pieces of it taken all along the file (other weights of the same
    uint64_t weights_hash;    //   size are seen)
    char app[16];             // the app's version
} ConvSig;

typedef struct {
    int used;
    uint32_t n;                         // the positions its point of return stands for
    uint64_t nonce, kv_bytes, bytes;    // the cache file's number, how far it counts, and both files' sizes
} ConvSlot;

typedef struct {
    char prefix[96];
    int slots;
    uint64_t quota, reserve;
    ConvSig sig;
    ConvSlot slot[CONV_SLOTS_MAX];
    uint8_t order[CONV_SLOTS_MAX];   // the slots, most recently used first
    int removed;                     // files removed when it was opened (another model or version, half written)
    volatile int* abort;             // optional: non-zero aborts an in-flight conv_save (returns -2, disk intact)
    char note[160];                  // why the last call kept or found nothing
} Conv;

// One run of memory, in the order the cache file holds them. Returns 0, or not 0 to stop.
typedef int (*ConvRunFn)(void* io, void* addr, uint64_t bytes);
// The cache's memory for positions [pos0, pos0 + n): calls run(io, ...) for every run of it, always in the same order
// (per_pos bytes per position in all). Returns 0, or not 0 when a run said so.
typedef int (*ConvRunsFn)(void* user, uint32_t pos0, uint32_t n, ConvRunFn run, void* io);

// Opens the store: looks at every slot's files and removes those that do not stand (see above).
void conv_open(Conv* c, const char* prefix, int slots, uint64_t quota, uint64_t reserve, const ConvSig* sig);
// The slot whose point of return is the furthest one that the prompt (n ids) begins with and that ends at or before
// position max; its positions in *at. -1: none.
int conv_find(Conv* c, const uint32_t* ids, uint32_t n, uint32_t max, uint32_t* at);
// The slot's state read into `state` (sig.state_bytes) and its cache into the memory `runs` gives. 0, or -1: a
// checksum or a read failed, the slot is removed, and whatever was read so far must not be used.
int conv_load(Conv* c, int slot, void* state, ConvRunsFn runs, void* user);
// Keeps the point after ids[0, n): `state` and the cache of those positions. A slot whose point the ids begin with is
// added to; otherwise a free one, or the least recently used one, is written anew. 0: kept; 1: it was there already;
// -1: not kept (c->note says why), and what was on the disk before stands as it was.
int conv_save(Conv* c, const uint32_t* ids, uint32_t n, const void* state, ConvRunsFn runs, void* user);
void conv_drop(Conv* c, int slot);
uint64_t conv_bytes(const Conv* c);   // all the slots' files
int64_t conv_free(const Conv* c);     // the free bytes of the disk the files are on; -1: the system does not say

uint32_t conv_crc32(uint32_t crc, const void* p, size_t n);

#endif
