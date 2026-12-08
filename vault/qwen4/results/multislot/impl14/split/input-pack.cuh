#pragma once

#include "ggml-backend.h"

// Packed upload of small host inputs (proc address "ggml_backend_cuda_set_tensors_packed", used by the scheduler
// through ggml_backend_meta_set_tensors_packed when GGML_SCHED_INPUT_PACK=1).
//
// The n host buffers srcs[i] (sizes[i] bytes each) are copied on the calling thread into one slot of a pinned, mapped
// ring of the backend, and one kernel on the backend stream writes them to the device addresses dsts[i]. It replaces
// one cudaMemcpyAsync per input and device. The bytes that land on the device and their order in the stream relative
// to the graph that reads them are the same as with one stream-ordered copy per input. The host buffers can be reused
// as soon as the call returns. A ring slot is written again only after the event recorded behind its kernel completed.
//
// dry_run = true: only checks that the batch fits (backend is CUDA, 1 <= n <= GGML_CUDA_INPUT_PACK_MAX_N, every size
// in 1..GGML_CUDA_INPUT_PACK_MAX_BYTES, the padded total fits a slot) and allocates the ring on first use; nothing is
// queued. Returns false when the batch cannot take this path (the caller then uses the per-tensor copies).
// dry_run = false: queues the batch; after a successful dry run of the same batch it does not fail.

#define GGML_CUDA_INPUT_PACK_MAX_N     64
#define GGML_CUDA_INPUT_PACK_MAX_BYTES 4096

bool ggml_backend_cuda_set_tensors_packed(ggml_backend_t backend, void * const * dsts, const void * const * srcs,
        const size_t * sizes, size_t n, bool dry_run);
