#pragma once

// GGML_CUDA_D2D_TRACE=1: log which call site issues device-to-device cudaMemcpyAsync copies, once per distinct
// (site, bytes, tensor name), at most 80 lines (debug: such a copy is a memcpy node of the CUDA graph and holds the
// stream for ~8-25 us while the SMs idle)

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>

static inline void ggml_cuda_d2d_trace(const char * site, const char * name, size_t nbytes) {
    static const bool on = getenv("GGML_CUDA_D2D_TRACE") != nullptr;
    if (!on) {
        return;
    }
    static std::mutex            mtx;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lock(mtx);
    const std::string key = std::string(site) + "|" + std::to_string(nbytes) + "|" + (name ? name : "");
    if (seen.size() < 80 && seen.insert(key).second) {
        fprintf(stderr, "D2D_TRACE %s bytes=%zu tensor=%s\n", site, nbytes, name ? name : "-");
    }
}
