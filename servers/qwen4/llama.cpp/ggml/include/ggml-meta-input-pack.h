#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// GGML_SCHED_INPUT_PACK=1 (2026-12-08): the scheduler hands the small host inputs of a split on a meta backend to this
// function instead of one ggml_backend_tensor_set_async per input. The inputs that are mirrored and contiguous are
// written with one packed upload per device (proc address "ggml_backend_cuda_set_tensors_packed" of the simple
// backends): the host data is copied into a pinned ring during the call, so it can be reused at once. Any other input,
// or every input when a device cannot take the packed path, goes through ggml_backend_tensor_set_async as before.
// Every input is queued on return, in stream order before anything queued later on the meta backend.
// Returns true when all inputs took the packed path (no host read pending), false when some went the per-tensor way.
GGML_API bool ggml_backend_meta_set_tensors_packed(ggml_backend_t backend, struct ggml_tensor * const * tensors,
        const void * const * data, const size_t * sizes, size_t n);

#ifdef __cplusplus
}
#endif
