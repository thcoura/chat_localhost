#pragma once
// Pieces of the sampled-pivot exact top-k (top-k.cu) that the fused indexer + top-k (lightning-indexer.cu) uses: the
// indexer computes the scores of the sample columns, top-k.cu takes the pivot of each row, the indexer emits the
// columns above the pivot while it computes the scores, and top-k.cu finishes the selection on those candidates.
#include "common.cuh"

// one state per cache line, so the atomics of different rows do not compete
struct alignas(128) top_k_sample_state {
    uint32_t pivot;
    int      count;
};

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

struct ggml_cuda_top_k_sample_plan {
    int stride;     // column step of the sample
    int m;          // sample size: columns 0, stride, 2*stride, ...
    int r;          // rank of the pivot in the sample
    int cap;        // candidates kept per row; a row outside [k, cap] takes the slow selection over the whole row
    int slow_every; // test knob: every Nth row takes the slow selection
};

// false when the sampled selection does not apply to this shape (or its scratch would need row chunks)
bool ggml_cuda_top_k_sample_get_plan(int64_t ncols, int64_t nrows, int64_t k, ggml_cuda_top_k_sample_plan & plan);
// pivot of each row from its sample: sample holds nrows rows of pitch floats, the first plan.m are the sample; resets the counts
void ggml_cuda_top_k_sample_pivot_launch(const float * sample, int pitch, int nrows, const ggml_cuda_top_k_sample_plan & plan,
        top_k_sample_state * st, cudaStream_t stream);
// selection on the candidates (cand: nrows x plan.cap columns, st[row].count of them), reads src only at the candidates
// of a row, or the whole row when its count is outside [k, cap]
void ggml_cuda_top_k_sample_finish_launch(const float * src, int * dst, const top_k_sample_state * st, const int * cand,
        int ncols, int nrows, int k, const ggml_cuda_top_k_sample_plan & plan, cudaStream_t stream);
