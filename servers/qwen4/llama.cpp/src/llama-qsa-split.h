#pragma once

// Split scoring of the k-pool indexer (qwen4exp, LLAMA_QSA_SPLIT_INDEXER): which pools each of the two devices scores.
// Of every `period` consecutive pools the first `first` go to device 0 and the others to device 1, so both devices
// see pools from the whole context at any fill. LLAMA_QSA_SPLIT_RATIO=first/period (default 1/2: the pools of even
// index on device 0, the odd ones on device 1). A device that is less loaded by the rest of the graph can take more.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct llama_qsa_split_ratio {
    uint32_t first  = 1;
    uint32_t period = 2;
};

static inline llama_qsa_split_ratio llama_qsa_split_ratio_get() {
    static const llama_qsa_split_ratio ratio = [] {
        llama_qsa_split_ratio r;
        const char * e = getenv("LLAMA_QSA_SPLIT_RATIO");
        unsigned a = 0, b = 0;
        if (e && sscanf(e, "%u/%u", &a, &b) == 2 && a > 0 && b > a && b <= 4096) {
            r.first  = a;
            r.period = b;
        }
        return r;
    }();
    return ratio;
}

// number of pools of device 0 among the pools [0, p)
static inline uint32_t llama_qsa_split_count0(uint32_t p) {
    const llama_qsa_split_ratio r = llama_qsa_split_ratio_get();
    return (p / r.period)*r.first + std::min(p % r.period, r.first);
}

// device of pool p
static inline int llama_qsa_split_dev(uint32_t p) {
    const llama_qsa_split_ratio r = llama_qsa_split_ratio_get();
    return p % r.period < r.first ? 0 : 1;
}
