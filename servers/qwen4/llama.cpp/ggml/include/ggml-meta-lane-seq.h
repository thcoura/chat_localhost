#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// GGML_META_LANE_SEQ=1 (lanes of a meta device, off by default): order the lanes per (state tensor, sequence) instead of
// per state tensor. A subgraph waits for the subgraphs of the other lanes that last touched the same per-cell state
// tensor (KV cache, indexer cache and tables, recurrent state) with a common sequence, so the graph of one set of
// sequences does not wait for the graph of a disjoint set. Other state tensors keep the order per tensor, or per row
// range (ggml_backend_meta_set_lane_rows). A graph without a sequence mask is a full barrier over all lanes.
GGML_API bool ggml_backend_meta_lane_seq_enabled(void);

// sequences the next graphs of the calling thread touch (bit s = sequence s), ~0 = all (the default): the caller must
// include every sequence whose cells the graph reads or writes, also cells it only moves
GGML_API void ggml_backend_meta_set_seq_mask(uint64_t mask);

// rows [r0, r1) of state tensor t that the next graphs of the calling thread touch (t = NULL: none)
GGML_API void ggml_backend_meta_set_lane_rows(const struct ggml_tensor * t, int64_t r0, int64_t r1);

// record the event on the streams of this lane only (a meta event otherwise covers the work of all lanes)
GGML_API void ggml_backend_meta_event_record_own(ggml_backend_t backend, ggml_backend_event_t event);

#ifdef __cplusplus
}
#endif
