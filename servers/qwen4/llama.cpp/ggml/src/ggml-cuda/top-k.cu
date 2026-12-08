#include <cmath>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <vector>
#include "argsort.cuh"
#include "top-k.cuh"
#include "top-k-sample.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
        histogram[b] = 0;
    }
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
        block_histograms[histogram_offset + b] = histogram[b];
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
        int count = 0;
        for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
            const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
            count += block_histograms[offset + b];
        }
        histogram[b] = count;
    }
    __syncthreads();

#ifdef GGML_CUDA_USE_CUB
    if constexpr (NBINS == BLOCK_SIZE) {
        // the bin the sequential scan below stops at, found with a suffix scan: thread t holds bin NBINS-1-t, the
        // selected bin is the one whose suffix sum first reaches the rank (bin 0 when none does), the same integers
        using block_scan = cub::BlockScan<int, BLOCK_SIZE>;
        __shared__ typename block_scan::TempStorage scan_tmp;
        __shared__ int sel_bin;
        __shared__ int sel_rank;

        const top_k_radix_state st = states[row];
        const int b    = NBINS - 1 - tid;
        const int h    = histogram[b];
        int       incl = 0;
        block_scan(scan_tmp).InclusiveSum(h, incl); // sum of bins b .. NBINS-1
        const int excl = incl - h;
        if (b == 1) {
            // no bin reaches the rank: the scan ends at bin 0 having taken bins 1 .. NBINS-1
            sel_bin  = 0;
            sel_rank = st.rank - incl;
        }
        __syncthreads();
        if (b > 0 ? (incl >= st.rank && excl < st.rank) : false) {
            sel_bin  = b;
            sel_rank = st.rank - excl;
        }
        __syncthreads();
        if (tid == 0) {
            top_k_radix_state state = st;
            state.rank         = sel_rank;
            state.prefix      |= (uint32_t) sel_bin << shift;
            state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
            states[row] = state;
        }
        return;
    }
#endif // GGML_CUDA_USE_CUB

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

// Compact mode (8-bit digits, GGML_CUDA_TOP_K_COMPACT): after the passes on the top 16 bits, one more pass over the row
// emits the keys above the 16-bit prefix and copies the keys inside it (the candidates) in column order, at offsets from
// the per-block histograms of the second pass. One block per row then resolves the low 16 bits and the ties (lowest
// columns first, as the gather kernel) on the candidates alone: 3 reads of the scores in place of 5, the same set.
template<int BLOCK_SIZE>
static __global__ void top_k_radix_compact(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int * __restrict__ cand_col,
        int ncols, int block_cols, int k, int blocks_per_row, int cap) {
    constexpr int NBINS     = 256;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_cnt[nwarps];

    const int row       = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t prefix = state->prefix;          // the top 16 bits
    const uint32_t mask   = 0xFFFF0000u;
    const int      bin2   = (prefix >> 16) & (NBINS - 1);

    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    // the keys above the prefix are selected, the keys inside it are counted
    int ncand = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        const uint32_t top = key & mask;
        if (top > prefix) {
            row_dst[atomicAdd(&state->greater_count, 1)] = (int) col;
        } else if (top == prefix) {
            ncand++;
        }
    }
    ncand = warp_reduce_sum<warp_size>(ncand);
    if (lane == 0) {
        warp_cnt[warp] = ncand;
    }

    // this block's candidates start after those of the earlier blocks (the second pass counted them per block)
    const int * hist_row = block_histograms + (size_t) row * blocks_per_row * NBINS + bin2;
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += hist_row[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_cnt[w];
    }

    int * rc = cand_col + (size_t) row * cap;
    for (int64_t tile = warp_begin; tile < warp_end; tile += warp_size) {
        const int64_t col = tile + lane;
        uint32_t key = 0;
        bool in = false;
        if (col < warp_end) {
            key = top_k_float_to_ordered(row_src[col]);
            in  = (key & mask) == prefix;
        }
        const ggml_cuda_thread_mask_t m = ggml_cuda_ballot(in);
        if (in) {
            const int p = pos + ggml_cuda_popc(m & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
            rc[p] = (int) col;
        }
        pos += ggml_cuda_popc(m);
    }
}

template<int BLOCK_SIZE>
static __global__ void top_k_radix_finish(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        const int * __restrict__ cand_col,
        int ncols, int k, int blocks_per_row, int cap) {
    constexpr int NBINS     = 256;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int hist[NBINS];
    __shared__ int warp_cnt[nwarps];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rank;

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    top_k_radix_state * state = &states[row];
    int * row_dst = dst + (size_t) row * k;
    const int   * rc      = cand_col + (size_t) row * cap;
    const float * row_src = src + (size_t) row * ncols;

    if (tid == 0) {
        s_prefix = state->prefix;
        s_rank   = state->rank;
    }
    // the candidates of the row: the second-pass counts of its prefix bin over all blocks
    int ncand = 0;
    {
        const int bin2 = (state->prefix >> 16) & (NBINS - 1);
        const int * hist_row = block_histograms + (size_t) row * blocks_per_row * NBINS + bin2;
        for (int b = tid; b < blocks_per_row; b += BLOCK_SIZE) {
            ncand += hist_row[b * NBINS];
        }
        ncand = warp_reduce_sum<warp_size>(ncand);
        if (lane == 0) {
            warp_cnt[warp] = ncand;
        }
        __syncthreads();
        ncand = 0;
        for (int w = 0; w < nwarps; ++w) {
            ncand += warp_cnt[w];
        }
        __syncthreads();
    }

    // the two low digits on the candidates
    for (int shift = 8; shift >= 0; shift -= 8) {
        const uint32_t mask = 0xFFFFFFFFu << (shift + 8);
        for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
            hist[b] = 0;
        }
        __syncthreads();
        const uint32_t prefix = s_prefix;
        for (int i = tid; i < ncand; i += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[rc[i]]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rank = s_rank;
            int bin = NBINS - 1;
            while (bin > 0 && hist[bin] < rank) {
                rank -= hist[bin--];
            }
            s_prefix = prefix | ((uint32_t) bin << shift);
            s_rank   = rank;
        }
        __syncthreads();
    }

    // the keys above the threshold, then the first rank ties in column order (the candidates are in column order)
    const uint32_t threshold = s_prefix;
    const int      rank      = s_rank;
    int base = 0;
    for (int t0 = 0; t0 < ncand; t0 += BLOCK_SIZE) {
        const int i = t0 + tid;
        bool tie = false;
        if (i < ncand) {
            const uint32_t key = top_k_float_to_ordered(row_src[rc[i]]);
            if (key > threshold) {
                row_dst[atomicAdd(&state->greater_count, 1)] = rc[i];
            } else {
                tie = key == threshold;
            }
        }
        const ggml_cuda_thread_mask_t m = ggml_cuda_ballot(tie);
        if (lane == 0) {
            warp_cnt[warp] = ggml_cuda_popc(m);
        }
        __syncthreads();
        int before = base;
        int total  = 0;
        for (int w = 0; w < nwarps; ++w) {
            before += w < warp ? warp_cnt[w] : 0;
            total  += warp_cnt[w];
        }
        if (tie) {
            const int p = before + ggml_cuda_popc(m & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
            if (p < rank) {
                row_dst[k - rank + p] = rc[i];
            }
        }
        base += total;
        __syncthreads();
    }
}

template <int RADIX_BITS>
static void top_k_radix_cuda_impl(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // compact mode keeps a candidate list of up to the whole row per row
    static const bool compact_env = [] { const char * e = getenv("GGML_CUDA_TOP_K_COMPACT"); return e && atoi(e) != 0; }();
    const bool compact = RADIX_BITS == 8 && compact_env;
    const int  cap     = blocks_per_row * block_cols;

    // chunk the rows to bound the histogram memory (and the candidate lists) to 64 MB
    const int64_t chunk_nrows = compact ?
        std::min(ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows),
                 ggml_cuda_chunk_nrows((size_t) cap * sizeof(int), nrows)) :
        ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);
    ggml_cuda_pool_alloc<int> cand_col(pool);
    if (compact) {
        cand_col.alloc((size_t) chunk_nrows * cap);
    }

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        if constexpr (RADIX_BITS == 8) {
            if (compact) {
                for (int shift = 24; shift >= 16; shift -= 8) {
                    top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                        <<<row_grid, BLOCK_SIZE, 0, stream>>>(src, states, histograms, ncols, block_cols, blocks_per_row, shift);
                    top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                        <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
                }
                top_k_radix_compact<BLOCK_SIZE><<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, dst, histograms, states, cand_col.get(), ncols, block_cols, k, blocks_per_row, cap);
                top_k_radix_finish<BLOCK_SIZE><<<iter_nrows, BLOCK_SIZE, 0, stream>>>(
                    src, dst, histograms, states, cand_col.get(), ncols, k, blocks_per_row, cap);
                src += (size_t) ncols * iter_nrows;
                dst += (size_t) k     * iter_nrows;
                continue;
            }
        }
        // digits from the top, the last one ends at bit 0 and may overlap bits the prefix already fixed (11-bit digits:
        // shifts 21, 10, 0), which select the same bin as the prefix
        for (int shift = 32 - RADIX_BITS; ; shift = shift > RADIX_BITS ? shift - RADIX_BITS : 0) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
            if (shift == 0) {
                break;
            }
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// Sampled pivot path (GGML_CUDA_TOP_K_SAMPLE=1): one read of the scores in place of five, the same selected set.
//   1. top_k_sample_pivot: one block per row reads a strided sample of the row (at most SAMPLE_MAX keys) and selects the
//      r-th largest key of the sample, the pivot. r is set so that about 3*k elements of the row are above the pivot.
//   2. top_k_sample_filter: the only full read. The columns whose key is above the pivot go to the candidate list of
//      the row (at most cap columns, the count keeps counting past cap).
//   3. top_k_sample_finish: one block per row. With k <= count <= cap the k-th largest key of the row is above the
//      pivot, so every key greater or equal to it is a candidate and the exact selection runs on the candidates alone.
//      Otherwise (count < k or count > cap, or the test knob GGML_CUDA_TOP_K_SAMPLE_SLOW_EVERY) the block runs the same
//      selection over the whole row: slow for that row, exact.
// The selection is the one of the radix path: all keys above the k-th largest key, then the ties of that key by lowest
// column. The order inside a row differs (as before, the keys above the threshold come in atomic order).
// Sources of the idea: sample-guided exact top-k for long-context sparse attention (arXiv 2609.08450), one-pass
// filtering with a sampled threshold and a run-time exactness check (arXiv 2608.12573).
template<int BLOCK_SIZE, int SAMPLE_MAX>
static __global__ void top_k_sample_pivot(
        const float * __restrict__ src, top_k_sample_state * __restrict__ st, int ncols, int stride, int m, int r) {
    __shared__ uint32_t keys[SAMPLE_MAX];
    __shared__ int      hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int      s_rank;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;

    for (int i = tid; i < m; i += BLOCK_SIZE) {
        keys[i] = top_k_float_to_ordered(row_src[(int64_t) i * stride]);
    }
    if (tid == 0) {
        s_prefix = 0;
        s_mask   = 0;
        s_rank   = r;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += BLOCK_SIZE) {
            hist[b] = 0;
        }
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t mask   = s_mask;
        for (int i = tid; i < m; i += BLOCK_SIZE) {
            const uint32_t key = keys[i];
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int bin  = 255;
            int rank = s_rank;
            while (bin > 0 && hist[bin] < rank) {
                rank -= hist[bin--];
            }
            s_rank    = rank;
            s_prefix |= (uint32_t) bin << shift;
            s_mask   |= (uint32_t) 255 << shift;
        }
        __syncthreads();
    }
    if (tid == 0) {
        st[row].pivot = s_prefix;
        st[row].count = 0;
    }
}

template<int BLOCK_SIZE>
static __global__ void top_k_sample_filter(
        const float * __restrict__ src, top_k_sample_state * __restrict__ st, int * __restrict__ cand,
        int ncols, int block_cols, int blocks_per_row, int cap) {
    const int row       = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid       = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    int * rc = cand + (size_t) row * cap;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    const uint32_t pivot = st[row].pivot;

    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > pivot) {
            const int pos = atomicAdd(&st[row].count, 1);
            if (pos < cap) {
                rc[pos] = (int) col;
            }
        }
    }
}

template<int BLOCK_SIZE>
static __global__ void top_k_sample_finish(
        const float * __restrict__ src, int * __restrict__ dst, const top_k_sample_state * __restrict__ st,
        const int * __restrict__ cand, int ncols, int k, int cap, int slow_every) {
    __shared__ int      hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int      s_rank;
    __shared__ int      s_cnt;
    __shared__ int      s_nties;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    int *         row_dst = dst + (size_t) row * k;
    const int *   rc      = cand + (size_t) row * cap;

    const int  count = st[row].count;
    const bool fast  = count >= k && count <= cap && !(slow_every > 0 && row % slow_every == 0);
    const int  n     = fast ? count : ncols; // the elements the selection runs on: the candidates, or the whole row

    // k-th largest key of the n elements
    if (tid == 0) {
        s_prefix = 0;
        s_mask   = 0;
        s_rank   = k;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += BLOCK_SIZE) {
            hist[b] = 0;
        }
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t mask   = s_mask;
        for (int i = tid; i < n; i += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[fast ? rc[i] : i]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int bin  = 255;
            int rank = s_rank;
            while (bin > 0 && hist[bin] < rank) {
                rank -= hist[bin--];
            }
            s_rank    = rank;
            s_prefix |= (uint32_t) bin << shift;
            s_mask   |= (uint32_t) 255 << shift;
        }
        __syncthreads();
    }
    const uint32_t threshold = s_prefix;
    const int      rank      = s_rank; // ties of the threshold to take, >= 1

    // the keys above the threshold, and the number of ties
    if (tid == 0) {
        s_cnt   = 0;
        s_nties = 0;
    }
    __syncthreads();
    int my_ties = 0;
    for (int i = tid; i < n; i += BLOCK_SIZE) {
        const int      col = fast ? rc[i] : i;
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            row_dst[atomicAdd(&s_cnt, 1)] = col;
        } else if (key == threshold) {
            my_ties++;
        }
    }
    if (my_ties > 0) {
        atomicAdd(&s_nties, my_ties);
    }
    __syncthreads();

    // the ties by lowest column: with more ties than slots, the rank-th smallest column of the ties (ncols < 2^24)
    uint32_t col_max = 0xffffffffu;
    if (s_nties > rank) {
        if (tid == 0) {
            s_prefix = 0;
            s_mask   = 0;
            s_rank   = rank;
        }
        __syncthreads();
        for (int shift = 16; shift >= 0; shift -= 8) {
            for (int b = tid; b < 256; b += BLOCK_SIZE) {
                hist[b] = 0;
            }
            __syncthreads();
            const uint32_t prefix = s_prefix;
            const uint32_t mask   = s_mask;
            for (int i = tid; i < n; i += BLOCK_SIZE) {
                const uint32_t col = (uint32_t) (fast ? rc[i] : i);
                if ((col & mask) == prefix && top_k_float_to_ordered(row_src[col]) == threshold) {
                    atomicAdd(&hist[(col >> shift) & 255], 1);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int bin = 0;
                int rk  = s_rank;
                while (bin < 255 && hist[bin] < rk) {
                    rk -= hist[bin++];
                }
                s_rank    = rk;
                s_prefix |= (uint32_t) bin << shift;
                s_mask   |= (uint32_t) 255 << shift;
            }
            __syncthreads();
        }
        col_max = s_prefix;
    }
    if (tid == 0) {
        s_cnt = 0;
    }
    __syncthreads();
    for (int i = tid; i < n; i += BLOCK_SIZE) {
        const int col = fast ? rc[i] : i;
        if ((uint32_t) col <= col_max && top_k_float_to_ordered(row_src[col]) == threshold) {
            row_dst[k - rank + atomicAdd(&s_cnt, 1)] = col;
        }
    }
}

// true when the sampled pivot path took the rows
static bool top_k_sample_plan(int64_t ncols, int64_t k, ggml_cuda_top_k_sample_plan & p) {
    static const bool enabled    = [] { const char * e = getenv("GGML_CUDA_TOP_K_SAMPLE"); return e && atoi(e) != 0; }();
    static const int  slow_every = [] { const char * e = getenv("GGML_CUDA_TOP_K_SAMPLE_SLOW_EVERY"); return e ? atoi(e) : 0; }();
    if (!enabled || ncols < 16 * (int64_t) k || ncols < 4096 || ncols >= (1 << 24)) {
        return false;
    }
    // GGML_CUDA_TOP_K_SAMPLE_MAX: keys in the sample of a row (256..8192, default 4096). The count of candidates is about
    // r*stride with a deviation of sqrt(r)*stride: the list holds the mean plus 10 deviations, so that a row almost
    // never overflows into the slow selection (one slow row makes the finish kernel as long as that row).
    static const int sample_max = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_SAMPLE_MAX");
        return e ? std::max(256, std::min(8192, atoi(e))) : 4096; // at most SAMPLE_MAX
    }();
    p.stride = (int) ((ncols + sample_max - 1) / sample_max);
    p.m      = (int) ((ncols + p.stride - 1) / p.stride);
    p.r      = (int) std::min<int64_t>(p.m, (3 * (int64_t) k * p.m + ncols - 1) / ncols + 6);
    p.cap    = (int) std::min<int64_t>(ncols, std::max<int64_t>(8 * (int64_t) k,
        (int64_t) ((p.r + 10.0 * sqrt((double) p.r)) * p.stride) + 64));
    p.slow_every = slow_every;
    return true;
}

constexpr int TOP_K_SAMPLE_BLOCK = 256;
constexpr int TOP_K_SAMPLE_MAX   = 8192;

bool ggml_cuda_top_k_sample_get_plan(int64_t ncols, int64_t nrows, int64_t k, ggml_cuda_top_k_sample_plan & plan) {
    // only the shapes that ggml_cuda_op_top_k_impl sends to the radix / sampled selection
    return ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC && ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
        top_k_sample_plan(ncols, k, plan) && ggml_cuda_chunk_nrows((size_t) plan.cap * sizeof(int), nrows) >= nrows;
}

void ggml_cuda_top_k_sample_pivot_launch(const float * sample, int pitch, int nrows, const ggml_cuda_top_k_sample_plan & plan,
        top_k_sample_state * st, cudaStream_t stream) {
    top_k_sample_pivot<TOP_K_SAMPLE_BLOCK, TOP_K_SAMPLE_MAX><<<nrows, TOP_K_SAMPLE_BLOCK, 0, stream>>>(sample, st, pitch, 1, plan.m, plan.r);
}

void ggml_cuda_top_k_sample_finish_launch(const float * src, int * dst, const top_k_sample_state * st, const int * cand,
        int ncols, int nrows, int k, const ggml_cuda_top_k_sample_plan & plan, cudaStream_t stream) {
    top_k_sample_finish<TOP_K_SAMPLE_BLOCK><<<nrows, TOP_K_SAMPLE_BLOCK, 0, stream>>>(src, dst, st, cand, ncols, k, plan.cap, plan.slow_every);
}

static bool top_k_sample_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = TOP_K_SAMPLE_BLOCK;
    constexpr int SAMPLE_MAX = TOP_K_SAMPLE_MAX;
    ggml_cuda_top_k_sample_plan p;
    if (!top_k_sample_plan(ncols, k, p)) {
        return false;
    }
    const int stride = p.stride, m = p.m, r = p.r, cap = p.cap, slow_every = p.slow_every;

    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) cap * sizeof(int), nrows);
    ggml_cuda_pool_alloc<top_k_sample_state> st(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int>                cand(pool, (size_t) chunk_nrows * cap);

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = (int) std::min(chunk_nrows, nrows - i);
        top_k_sample_pivot<BLOCK_SIZE, SAMPLE_MAX><<<iter_nrows, BLOCK_SIZE, 0, stream>>>(src, st.get(), ncols, stride, m, r);
        top_k_sample_filter<BLOCK_SIZE><<<blocks_per_row * iter_nrows, BLOCK_SIZE, 0, stream>>>(
            src, st.get(), cand.get(), ncols, block_cols, blocks_per_row, cap);
        top_k_sample_finish<BLOCK_SIZE><<<iter_nrows, BLOCK_SIZE, 0, stream>>>(
            src, dst, st.get(), cand.get(), ncols, k, cap, slow_every);
        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
    return true;
}

// GGML_CUDA_TOP_K_RADIX_BITS: 8 (default, 4 passes) or 11 (3 passes over the scores, measured slower: the bin scan and
// the 8x larger histograms cost more than the pass saved); the same selected set
static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    static const int bits = [] { const char * e = getenv("GGML_CUDA_TOP_K_RADIX_BITS"); return e ? atoi(e) : 8; }();
    if (top_k_sample_cuda(pool, src, dst, ncols, nrows, k, stream)) {
        return;
    }
    if (bits == 8) {
        top_k_radix_cuda_impl<8>(pool, src, dst, ncols, nrows, k, stream);
    } else {
        top_k_radix_cuda_impl<11>(pool, src, dst, ncols, nrows, k, stream);
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// GGML_CUDA_TOPK_DUMP=file (with GGML_CUDA_NO_GRAPH=1): append the sorted picks of the first row of each small top-k
// (decode: at most 2 rows) computed on device 0, to compare the selections of two runs (debug)
static void ggml_cuda_top_k_dump(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    static const char * path = getenv("GGML_CUDA_TOPK_DUMP");
    if (path == nullptr || ctx.device != 0 || ggml_nrows(dst) > 2 || dst->ne[0] > 65536) {
        return;
    }
    const int k = (int) dst->ne[0];
    std::vector<int> v(k);
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cs));
    if (cs != cudaStreamCaptureStatusNone) {
        return; // inside a CUDA graph capture (GGML_CUDA_NO_GRAPH not set)
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    CUDA_CHECK(cudaMemcpy(v.data(), dst->data, k * sizeof(int), cudaMemcpyDeviceToHost));
    std::sort(v.begin(), v.end());
    static FILE * f = fopen(path, "w");
    if (f) {
        fprintf(f, "%s %d %lld:", dst->name, k, (long long) dst->src[0]->ne[0]);
        for (int x : v) fprintf(f, " %d", x);
        fprintf(f, "\n");
        fflush(f);
    }
}

// GGML_CUDA_TOPK_ROWS=file (with GGML_CUDA_NO_GRAPH=1): every GGML_CUDA_TOPK_ROWS_EVERY-th (default 40) top-k of at
// least 64 rows on device 0 appends [int32 ncols, k, nrows, name_len][name][float scores of row 0][float scores of the
// last row] to the file: real score rows to study selection strategies offline (debug)
static void ggml_cuda_top_k_rows_dump(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    static const char * path = getenv("GGML_CUDA_TOPK_ROWS");
    if (path == nullptr || ctx.device != 0 || ggml_nrows(dst) < 64) {
        return;
    }
    static const int every = [] { const char * e = getenv("GGML_CUDA_TOPK_ROWS_EVERY"); return e ? std::max(1, atoi(e)) : 40; }();
    static int64_t calls = 0;
    if (calls++ % every != 0) {
        return;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cs));
    if (cs != cudaStreamCaptureStatusNone) {
        return;
    }
    const ggml_tensor * src = dst->src[0];
    const int ncols = (int) src->ne[0];
    const int nrows = (int) ggml_nrows(src);
    std::vector<float> v(2 * (size_t) ncols);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    CUDA_CHECK(cudaMemcpy(v.data(), src->data, ncols * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(v.data() + ncols, (const float *) src->data + (size_t) (nrows - 1) * ncols, ncols * sizeof(float), cudaMemcpyDeviceToHost));
    static FILE * f = fopen(path, "wb");
    if (f) {
        const int hdr[4] = { ncols, (int) dst->ne[0], nrows, (int) strlen(dst->name) };
        fwrite(hdr, sizeof(int), 4, f);
        fwrite(dst->name, 1, hdr[3], f);
        fwrite(v.data(), sizeof(float), v.size(), f);
        fflush(f);
    }
}

static void ggml_cuda_op_top_k_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_top_k_impl(ctx, dst);
    ggml_cuda_top_k_dump(ctx, dst);
    ggml_cuda_top_k_rows_dump(ctx, dst);
}

static void ggml_cuda_op_top_k_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    // cub::DeviceTopK (CCCL <= 3.5) only implements determinism::not_guaranteed: when several items tie at the k-th
    // position the subset it returns can change from run to run (seen as temp-0 decode output flips at 300K in qwen4exp,
    // whose 4-head ReLU indexer gives many exactly equal scores). The radix path resolves ties toward the lowest columns.
    // GGML_CUDA_TOP_K_CUB=1 keeps DeviceTopK for the few-row case
    static const bool use_cub = [] { const char * e = getenv("GGML_CUDA_TOP_K_CUB"); return e && atoi(e) != 0; }();
    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD || !use_cub) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
