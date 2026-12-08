#include "top-k-mask.cuh"
#include "convert.cuh"

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
#endif // GGML_CUDA_USE_CUB

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// one thread per list entry, blockIdx.x is the row: the cell of a live pick or an extra cell, else -1
template <typename T>
static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t aff_base, // >= 0: affine blocks (ggml_top_k_rows_affine), the cells base + n_blk*pick + k
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const int64_t e = int64_t(blockIdx.y)*blockDim.x + threadIdx.x;
    if (e < n_res) {
        int32_t c = -1;
        if (e < n_top*n_blk) {
            const int32_t p = top_k_row[(e / n_blk)*sk0];
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            if (live) {
                c = blocks ? (sb0 ? blocks[(e % n_blk)*sb0 + p*sb1] : blocks[p*sb1] + (int32_t) (e % n_blk) - (int32_t) (n_blk - 1)) : (aff_base >= 0 ? (int32_t) (aff_base + (int64_t) p*n_blk + (e % n_blk)) : p); // sb0 == 0: rep mode
            }
        } else if (e < n_top*n_blk + n_extra) {
            c = extra[(e - n_top*n_blk)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[e] = c;
        } else {
            dst_row[e] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

// one block per group of n_group rows: mark the rows in which each pick is live, then list the marked picks in pick order
// the rows past ne1 that complete the last group have no picks and no extra cells
template <typename T, int block_size>
static __global__ void top_k_rows_grouped_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst, uint32_t * rows_of_all,
        const int64_t n_res, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t aff_base, // >= 0: affine blocks (ggml_top_k_rows_affine), the cells base + n_blk*pick + k
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1*ne2);

    uint32_t * rows_of = rows_of_all + ig*n_pick;

    // the list stores the cell once, the mask stores each row's visibility of it
    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[g*sd1 + i2*sd2 + i3*sd3 + e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        }
    };

    ggml_cuda_pdl_sync();

    for (int64_t p = threadIdx.x; p < n_pick; p += block_size) {
        rows_of[p] = 0;
    }
    __syncthreads();

    for (int64_t k = threadIdx.x; k < n_group*n_top; k += block_size) {
        const int     j  = k / n_top;
        const int64_t i1 = g*n_group + j;
        if (i1 >= ne1) {
            break;
        }
        const int32_t p  = top_k[(k % n_top)*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        atomicOr(rows_of + p, 1u << j);
    }
    __syncthreads();

    // compact the marked picks: block-wide exclusive count per chunk of block_size picks
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = block_size / warp_size;
    using lane_mask_t = std::conditional_t<warp_size == 64, uint64_t, uint32_t>;
    constexpr uint64_t ballot_mask = ~(lane_mask_t) 0;
    const auto popc = [](const lane_mask_t mask) {
        if constexpr (warp_size == 64) {
            return __popcll(mask);
        } else {
            return __popc(mask);
        }
    };
    __shared__ int warp_count[n_warps];
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    int64_t n_listed = 0;
    for (int64_t p0 = 0; p0 < n_pick; p0 += block_size) {
        const int64_t  p    = p0 + threadIdx.x;
        const uint32_t rows = p < n_pick ? rows_of[p] : 0;

        const lane_mask_t ballot = (lane_mask_t) ggml_cuda_ballot(rows != 0, ballot_mask);
        if (lane == 0) {
            warp_count[warp] = popc(ballot);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < n_warps; ++w) {
            before += w < warp ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        __syncthreads();

        if (rows != 0) {
            const int64_t e0 = (n_listed + before + popc(ballot & (((lane_mask_t) 1 << lane) - 1)))*n_blk;
            for (int64_t i = 0; i < n_blk; ++i) {
                emit(e0 + i, blocks ? (sb0 ? blocks[i*sb0 + p*sb1] : blocks[p*sb1] + (int32_t) i - (int32_t) (n_blk - 1)) : (aff_base >= 0 ? (int32_t) (aff_base + (int64_t) p*n_blk + i) : (int32_t) p), rows); // sb0 == 0: rep mode
            }
        }
        n_listed += total;
    }

    // each row's own extra cells, then the padding
    const int64_t e_extra = n_listed*n_blk;
    for (int64_t k = threadIdx.x; k < n_group*n_extra; k += block_size) {
        const int     j  = k / n_extra;
        const int64_t i1 = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    for (int64_t e = e_extra + n_group*n_extra + threadIdx.x; e < n_res; e += block_size) {
        emit(e, -1, 0);
    }
}


// one block per row, n_group == 1: the live picks in ascending pick order, then the row's extra cells, then -1
// the same layout as the grouped kernel with groups of one row. top_k returns its picks unordered (and the order can
// change from call to call), and flash attention accumulates in list order, so an ordered list keeps the result
// deterministic. bitonic sort of the picks in shared memory, nt is a power of 2 >= n_top
template <typename T, int nt>
static __global__ void top_k_rows_sorted_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t aff_base, // >= 0: affine blocks (ggml_top_k_rows_affine), the cells base + n_blk*pick + k
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    __shared__ int32_t keys[nt];
    __shared__ int     n_live_s;

    ggml_cuda_pdl_sync();

    const int tid = threadIdx.x;
    {
        int32_t key = INT_MAX;
        if (tid < n_top) {
            const int32_t p = top_k_row[tid*sk0];
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            key = live ? p : INT_MAX;
        }
        keys[tid] = key;
    }
    if (tid == 0) {
        n_live_s = 0;
    }
    __syncthreads();

    auto bitonic_sort = [&]() {
#pragma unroll
        for (int k = 2; k <= nt; k *= 2) {
#pragma unroll
            for (int j = k/2; j > 0; j /= 2) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const int32_t a = keys[tid];
                    const int32_t b = keys[ixj];
                    if (((tid & k) == 0) == (a > b)) {
                        keys[tid] = b;
                        keys[ixj] = a;
                    }
                }
                __syncthreads();
            }
        }
    };
    bitonic_sort();

    // a pick listed twice by top_k (fewer picks than n_top) is listed once, as in the grouped kernel
    {
        const bool dup = tid > 0 && keys[tid] != INT_MAX && keys[tid] == keys[tid - 1];
        __syncthreads();
        const bool any_dup = __syncthreads_or(dup);
        if (any_dup) {
            if (dup) {
                keys[tid] = INT_MAX;
            }
            __syncthreads();
            bitonic_sort();
        }
    }

    // live picks are distinct and sorted first: the count is the first INT_MAX
    if (keys[tid] != INT_MAX && (tid == nt - 1 || keys[tid + 1] == INT_MAX)) {
        n_live_s = tid + 1;
    }
    __syncthreads();
    const int64_t n_live  = n_live_s;
    const int64_t e_extra = n_live*n_blk;

    for (int64_t e = tid; e < n_res; e += nt) {
        int32_t c = -1;
        if (e < e_extra) {
            const int32_t p = keys[e / n_blk];
            c = blocks ? (sb0 ? blocks[(e % n_blk)*sb0 + p*sb1] : blocks[p*sb1] + (int32_t) (e % n_blk) - (int32_t) (n_blk - 1)) : (aff_base >= 0 ? (int32_t) (aff_base + (int64_t) p*n_blk + (e % n_blk)) : p); // sb0 == 0: rep mode
        } else if (e < e_extra + n_extra) {
            c = extra[(e - e_extra)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }
        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[e] = c;
        } else {
            dst_row[e] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}


#ifdef GGML_CUDA_USE_CUB
// the same lists as top_k_rows_sorted_kernel through a block radix sort over the bits of n_pick (dead picks take the
// key n_pick), then a block scan drops the repeated picks: ~4x faster than the bitonic network at n_top = 512
template <typename T, int nt, int ipt>
static __global__ void top_k_rows_radix_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra, const int end_bit,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t aff_base, // >= 0: affine blocks (ggml_top_k_rows_affine), the cells base + n_blk*pick + k
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    using block_sort = cub::BlockRadixSort<int32_t, nt, ipt>;
    using block_scan = cub::BlockScan<int, nt>;
    __shared__ union {
        typename block_sort::TempStorage sort;
        typename block_scan::TempStorage scan;
    } tmp;
    __shared__ int32_t sorted[nt*ipt];
    __shared__ int32_t uniq[nt*ipt];

    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;
    const int32_t   dead      = (int32_t) n_pick;

    ggml_cuda_pdl_sync();

    const int tid = threadIdx.x;
    int32_t key[ipt];
#pragma unroll
    for (int i = 0; i < ipt; ++i) {
        const int k = tid*ipt + i;
        key[i] = dead;
        if (k < n_top) {
            const int32_t p = top_k_row[k*sk0];
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            key[i] = live ? p : dead;
        }
    }

    block_sort(tmp.sort).Sort(key, 0, end_bit);
#pragma unroll
    for (int i = 0; i < ipt; ++i) {
        sorted[tid*ipt + i] = key[i];
    }
    __syncthreads();

    int keep[ipt];
    int pos[ipt];
#pragma unroll
    for (int i = 0; i < ipt; ++i) {
        const int k = tid*ipt + i;
        keep[i] = key[i] != dead && (k == 0 || sorted[k - 1] != key[i]);
    }
    int n_live = 0;
    block_scan(tmp.scan).ExclusiveSum(keep, pos, n_live);
#pragma unroll
    for (int i = 0; i < ipt; ++i) {
        if (keep[i]) {
            uniq[pos[i]] = key[i];
        }
    }
    __syncthreads();

    const int64_t e_extra = int64_t(n_live)*n_blk;
    for (int64_t e = tid; e < n_res; e += nt) {
        int32_t c = -1;
        if (e < e_extra) {
            const int32_t p = uniq[e / n_blk];
            c = blocks ? (sb0 ? blocks[(e % n_blk)*sb0 + p*sb1] : blocks[p*sb1] + (int32_t) (e % n_blk) - (int32_t) (n_blk - 1)) : (aff_base >= 0 ? (int32_t) (aff_base + (int64_t) p*n_blk + (e % n_blk)) : p); // sb0 == 0: rep mode
        } else if (e < e_extra + n_extra) {
            c = extra[(e - e_extra)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }
        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[e] = c;
        } else {
            dst_row[e] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}
#endif // GGML_CUDA_USE_CUB


#ifdef GGML_CUDA_USE_CUB
// groups of up to 8 rows (the prompt lists): the same lists as top_k_rows_grouped_kernel, built from the n_group*n_top
// picks of the group instead of a scan over all n_pick picks: a block radix sort of (pick << 3 | row), the rows of each
// pick OR-ed, the distinct picks compacted by a block scan in ascending pick order. One block per group
template <typename T, int NT, int IPT>
__launch_bounds__(NT)
static __global__ void top_k_rows_grouped_sort_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra, const int end_bit,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t aff_base, // >= 0: affine blocks (ggml_top_k_rows_affine), the cells base + n_blk*pick + k
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    using block_sort = cub::BlockRadixSort<uint32_t, NT, IPT>;
    using block_scan = cub::BlockScan<int, NT>;
    __shared__ union {
        typename block_sort::TempStorage sort;
        typename block_scan::TempStorage scan;
    } tmp;
    __shared__ uint32_t skeys[NT*IPT];
    __shared__ uint32_t uniq[NT*IPT]; // pick << 8 | rows

    constexpr uint32_t dead = 0xFFFFFFFFu;

    ggml_cuda_pdl_lc();

    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1*ne2);
    const int     tid = threadIdx.x;

    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[g*sd1 + i2*sd2 + i3*sd3 + e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        }
    };

    ggml_cuda_pdl_sync();

    uint32_t key[IPT];
#pragma unroll
    for (int it = 0; it < IPT; ++it) {
        const int64_t k = int64_t(tid)*IPT + it;
        key[it] = dead;
        if (k < int64_t(n_group)*n_top) {
            const int     j  = (int) (k / n_top);
            const int64_t i1 = g*n_group + j;
            if (i1 < ne1) {
                const int32_t p = top_k[(k % n_top)*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
                bool live = p >= 0 && p < n_pick;
                if (live && score) {
                    live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
                }
                if (live) {
                    key[it] = ((uint32_t) p << 3) | (uint32_t) j;
                }
            }
        }
    }

    block_sort(tmp.sort).Sort(key, 0, end_bit);
#pragma unroll
    for (int it = 0; it < IPT; ++it) {
        skeys[tid*IPT + it] = key[it];
    }
    __syncthreads();

    int      first[IPT];
    int      pos[IPT];
    uint32_t rows[IPT];
#pragma unroll
    for (int it = 0; it < IPT; ++it) {
        const int k = tid*IPT + it;
        const uint32_t kk = skeys[k];
        first[it] = kk != dead && (k == 0 || (skeys[k - 1] >> 3) != (kk >> 3));
        rows[it]  = 0;
        if (first[it]) {
            for (int m = k; m < NT*IPT && skeys[m] != dead && (skeys[m] >> 3) == (kk >> 3); ++m) {
                rows[it] |= 1u << (skeys[m] & 7);
            }
        }
    }
    int n_listed = 0;
    block_scan(tmp.scan).ExclusiveSum(first, pos, n_listed);
#pragma unroll
    for (int it = 0; it < IPT; ++it) {
        if (first[it]) {
            uniq[pos[it]] = ((skeys[tid*IPT + it] >> 3) << 8) | rows[it];
        }
    }
    __syncthreads();

    for (int64_t e = tid; e < int64_t(n_listed)*n_blk; e += NT) {
        const int64_t  u  = e / n_blk;
        const int64_t  i  = e % n_blk;
        const uint32_t pr = uniq[u];
        const int32_t  p  = (int32_t) (pr >> 8);
        emit(e, blocks ? (sb0 ? blocks[i*sb0 + p*sb1] : blocks[p*sb1] + (int32_t) i - (int32_t) (n_blk - 1)) : (aff_base >= 0 ? (int32_t) (aff_base + (int64_t) p*n_blk + i) : p), pr & 0xFFu);
    }

    const int64_t e_extra = int64_t(n_listed)*n_blk;
    for (int64_t k = tid; k < int64_t(n_group)*n_extra; k += NT) {
        const int     j  = (int) (k / n_extra);
        const int64_t i1 = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    for (int64_t e = e_extra + int64_t(n_group)*n_extra + tid; e < n_res; e += NT) {
        emit(e, -1, 0);
    }
}
#endif // GGML_CUDA_USE_CUB

template <typename T>
static void top_k_rows_grouped_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];
    // op param 2 > 0: rep mode (ggml_top_k_rows_rep), blocks is the rep cell of each pick and the param the block size
    const int32_t rep_blk = ggml_get_op_params_i32(dst, 2);
    const int64_t r_n_blk = rep_blk > 0 ? rep_blk : (blocks ? blocks->ne[0] : 1);
    const int64_t r_sb0   = rep_blk > 0 || !blocks ? 0 : blocks->nb[0]/sizeof(int32_t);
    const int64_t r_sb1   = !blocks ? 0 : rep_blk > 0 ? blocks->nb[0]/sizeof(int32_t) : blocks->nb[1]/sizeof(int32_t);
    // op params 3, 4: affine mode (blocks is null), the base cell of the blocks n_blk*pick ..
    const int64_t r_aff   = ggml_get_op_params_i32(dst, 3) ? (int64_t) ggml_get_op_params_i32(dst, 4) : -1;
    GGML_UNUSED(r_n_blk); GGML_UNUSED(r_sb0); GGML_UNUSED(r_sb1); GGML_UNUSED(r_aff);

    const int32_t n_kv    = ggml_get_op_params_i32(dst, 0);
    const int     n_group = ggml_get_op_params_i32(dst, 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_pick  = blocks ? (rep_blk > 0 ? blocks->ne[0] : blocks->ne[1]) : score ? score->ne[0] : n_kv;
    const int64_t n_grp1  = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(n_groups <= INT_MAX);

#ifdef GGML_CUDA_USE_CUB
    // the sort-based kernel: groups of up to 8 rows, up to 4096 picks per group, picks < 2^24 (GGML_CUDA_TOP_K_ROWS_GROUP_SORT=0 off)
    static const bool group_sort = [] { const char * e = getenv("GGML_CUDA_TOP_K_ROWS_GROUP_SORT"); return !e || atoi(e) != 0; }();
    if (group_sort && n_group <= 8 && int64_t(n_group)*top_k->ne[0] <= 512*8 && n_pick < (int64_t(1) << 24)) {
        int end_bit = 1;
        while (end_bit < 32 && (int64_t(1) << end_bit) <= (n_pick << 3)) {
            ++end_bit;
        }
        const size_t si = sizeof(int32_t);
        const size_t sf = sizeof(float);
        const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3(n_groups, 1, 1), dim3(512, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(top_k_rows_grouped_sort_kernel<T, 512, 8>, lp,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
            top_k->ne[0], n_pick, r_n_blk, extra ? extra->ne[0] : 0, end_bit,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            r_sb0, r_sb1, r_aff,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
        return;
    }
#endif // GGML_CUDA_USE_CUB

    ggml_cuda_pool_alloc<uint32_t> rows_of(ctx.pool(), n_groups*n_pick);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(n_groups, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data, rows_of.get(),
            n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
            top_k->ne[0], n_pick, r_n_blk, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            r_sb0, r_sb1, r_aff,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

template <typename T>
static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];
    // op param 2 > 0: rep mode (ggml_top_k_rows_rep), blocks is the rep cell of each pick and the param the block size
    const int32_t rep_blk = ggml_get_op_params_i32(dst, 2);
    const int64_t r_n_blk = rep_blk > 0 ? rep_blk : (blocks ? blocks->ne[0] : 1);
    const int64_t r_sb0   = rep_blk > 0 || !blocks ? 0 : blocks->nb[0]/sizeof(int32_t);
    const int64_t r_sb1   = !blocks ? 0 : rep_blk > 0 ? blocks->nb[0]/sizeof(int32_t) : blocks->nb[1]/sizeof(int32_t);
    // op params 3, 4: affine mode (blocks is null), the base cell of the blocks n_blk*pick ..
    const int64_t r_aff   = ggml_get_op_params_i32(dst, 3) ? (int64_t) ggml_get_op_params_i32(dst, 4) : -1;
    GGML_UNUSED(r_n_blk); GGML_UNUSED(r_sb0); GGML_UNUSED(r_sb1); GGML_UNUSED(r_aff);

    if (ggml_get_op_params_i32(dst, 1) > 1) {
        top_k_rows_grouped_cuda<T>(ctx, dst);
        return;
    }

    const int32_t n_kv  = ggml_get_op_params_i32(dst, 0);
    const int64_t n_res = dst->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T));

    const int64_t n_pick = blocks ? (rep_blk > 0 ? blocks->ne[0] : blocks->ne[1]) : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    // ordered lists (see top_k_rows_sorted_kernel), GGML_CUDA_TOP_K_ROWS_UNSORTED=1 keeps the top_k order
    static const bool unsorted = [] { const char * e = getenv("GGML_CUDA_TOP_K_ROWS_UNSORTED"); return e && atoi(e) != 0; }();
    if (!unsorted && top_k->ne[0] <= 1024) {
        const int64_t n_top = top_k->ne[0];
        const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(dim3(ggml_nrows(dst), 1, 1),
            dim3(n_top <= 128 ? 128 : n_top <= 256 ? 256 : n_top <= 512 ? 512 : 1024, 1, 1), 0, ctx.stream());
        auto launch = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, lp,
                (const int32_t *) top_k->data,
                score  ? (const float   *) score->data  : nullptr,
                blocks ? (const int32_t *) blocks->data : nullptr,
                extra  ? (const int32_t *) extra->data  : nullptr,
                (T *) dst->data,
                n_res, dst->ne[1], dst->ne[2], n_kv,
                n_top, n_pick, r_n_blk, extra ? extra->ne[0] : 0,
                dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
                top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                r_sb0, r_sb1, r_aff,
                extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
        };
#ifdef GGML_CUDA_USE_CUB
        // opt-in (GGML_CUDA_TOP_K_ROWS_RADIX=1): same lists, measured equal to the bitonic kernel end to end
        static const bool radix = [] { const char * e = getenv("GGML_CUDA_TOP_K_ROWS_RADIX"); return e && atoi(e) != 0; }();
        if (radix && n_pick < INT_MAX) {
            int end_bit = 1;
            while (end_bit < 31 && (int64_t(1) << end_bit) <= n_pick) {
                ++end_bit;
            }
            auto launch_radix = [&](auto kernel, const int nthreads) {
                const ggml_cuda_kernel_launch_params lpr = ggml_cuda_kernel_launch_params(dim3(ggml_nrows(dst), 1, 1),
                    dim3(nthreads, 1, 1), 0, ctx.stream());
                ggml_cuda_kernel_launch(kernel, lpr,
                    (const int32_t *) top_k->data,
                    score  ? (const float   *) score->data  : nullptr,
                    blocks ? (const int32_t *) blocks->data : nullptr,
                    extra  ? (const int32_t *) extra->data  : nullptr,
                    (T *) dst->data,
                    n_res, dst->ne[1], dst->ne[2], n_kv,
                    n_top, n_pick, r_n_blk, extra ? extra->ne[0] : 0, end_bit,
                    dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
                    top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                    score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                    r_sb0, r_sb1, r_aff,
                    extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
            };
            // one key per thread: the list emission (n_res entries over 2 blocks in decode) needs the threads
            if (n_top <= 128) {
                launch_radix(top_k_rows_radix_kernel<T, 128, 1>, 128);
            } else if (n_top <= 512) {
                launch_radix(top_k_rows_radix_kernel<T, 512, 1>, 512);
            } else {
                launch_radix(top_k_rows_radix_kernel<T, 512, 2>, 512);
            }
            return;
        }
#endif // GGML_CUDA_USE_CUB
        if (n_top <= 128) {
            launch(top_k_rows_sorted_kernel<T, 128>);
        } else if (n_top <= 256) {
            launch(top_k_rows_sorted_kernel<T, 256>);
        } else if (n_top <= 512) {
            launch(top_k_rows_sorted_kernel<T, 512>);
        } else {
            launch(top_k_rows_sorted_kernel<T, 1024>);
        }
        return;
    }

    const int block_size = 256;

    GGML_ASSERT((n_res + block_size - 1)/block_size <= 65535);
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), (n_res + block_size - 1)/block_size, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_kernel<T>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, dst->ne[1], dst->ne[2], n_kv,
            top_k->ne[0], n_pick, r_n_blk, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            r_sb0, r_sb1, r_aff,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_cuda<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
