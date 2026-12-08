#pragma once
// GGML_CUDA_ADDR_TRACE=<file>: one line per device allocation (device, address range, what), to map the address of an
// MMU fault (Xid 31) to the buffer it falls in or next to.
#include <cstdio>
#include <cstdlib>
#include <cstdint>

static inline void ggml_cuda_addr_trace(const char * what, int device, const void * ptr, size_t size) {
    static FILE * f = [] { const char * e = getenv("GGML_CUDA_ADDR_TRACE"); return e ? fopen(e, "a") : nullptr; }();
    if (f) {
        fprintf(f, "dev %d  %012llx - %012llx  %10.2f MiB  %s\n", device, (unsigned long long) (uintptr_t) ptr,
                (unsigned long long) ((uintptr_t) ptr + size), size / 1048576.0, what);
        fflush(f);
    }
}
