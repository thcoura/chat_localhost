#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// How the next graph computes of a scheduler wait for the host reads of their async input copies (2026-12-08):
// 0 = as GGML_SCHED_HOST_READ_EVENT says (the default), 1 = synchronize the split backend right after the copies,
// 2 = record an event and wait on it only before the host data can be overwritten (the next set_inputs via
// ggml_backend_sched_wait_host_reads, or a CPU split). The device work and its order are the same in all three.
GGML_API void ggml_backend_sched_set_host_read_mode(ggml_backend_sched_t sched, int mode);

#ifdef __cplusplus
}
#endif
