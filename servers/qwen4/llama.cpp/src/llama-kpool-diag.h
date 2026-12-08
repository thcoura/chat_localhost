#pragma once

#include "llama.h"

#include <cstdint>
#include <cstdlib>

// LLAMA_KPOOL_SLOT_DIAG=1 (qwen4exp, LLAMA_KPOOL_COMPACT=1): count, per sequence, the scored pools whose pooled-key slot
// is wrong. Off by default. The counters cover every ubatch that scored the sequence's pools since the last take.
struct llama_kpool_slot_diag {
    uint64_t n_ubatch    = 0; // ubatches that scored this sequence's pools
    uint64_t n_ubatch_bad = 0; // of them, ubatches with at least one bad pool
    uint64_t n_read      = 0; // pools scored, summed over the ubatches
    uint64_t n_missing   = 0; // the rep cell has no slot, or its slot went to another rep
    uint64_t n_dead      = 0; // the rep cell keeps its slot, but the slot is marked free
    uint64_t n_shared    = 0; // the slot was already read for another live pool in the same ubatch
    uint64_t n_pad_read  = 0; // the pool was read from a padding slot
    uint64_t n_pad_write = 0; // a new pool of this sequence was written to a padding slot
    uint64_t n_share_acq = 0; // a new pool took a slot that a live pool still held (pslot_acquire, layout update)
    uint64_t max_bad     = 0; // most bad pools (missing + dead + shared) in one ubatch
};

static inline bool llama_kpool_slot_diag_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_KPOOL_SLOT_DIAG"); return e && atoi(e) != 0; }();
    return on;
}

// copies the counters of seq_id and resets them. Returns false when the diagnostic is off or the context has no compact
// pooled keys
LLAMA_API bool llama_kpool_slot_diag_take(llama_context * ctx, llama_seq_id seq_id, llama_kpool_slot_diag * out);
