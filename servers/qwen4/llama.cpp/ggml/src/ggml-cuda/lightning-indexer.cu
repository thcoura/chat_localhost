#include "common.cuh"
#include "lightning-indexer.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"
#include "mma.cuh"
#include "top-k-sample.cuh"

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        const int32_t * KI, // optional rows of K (ggml_lightning_indexer_idx)
        const int32_t * MR  // optional range mask I32 [2, n_batch] in place of M (n_stream 1)
    ) {

    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    // range mask with one token per block: a key block outside the token's range only gets -inf, no score
    if (MR && gridDim.y == n_batch) {
        const int t = blockIdx.y;
        if (start_kv_block >= MR[2*t + 1] || start_kv_block + K_VECS_PER_BLOCK <= MR[2*t]) {
            if (tid < K_VECS_PER_BLOCK && start_kv_block + tid < n_kv) {
                ((float *) ((char *) dst + t*nb1))[start_kv_block + tid] = -INFINITY;
            }
            return;
        }
    }


    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + (KI ? (int64_t) KI[i_kv] : (int64_t) i_kv)*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + (KI ? (int64_t) KI[i_kv] : (int64_t) i_kv)*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    // a block scores its keys for the tokens blockIdx.y, blockIdx.y + gridDim.y, ...: the decode launch (gridDim.y = 1)
    // reads each key once for the whole batch
    for (int i_batch = blockIdx.y; i_batch < n_batch; i_batch += gridDim.y) {
    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            if (MR) {
                dst_base[i_kv] = dst_shared[tid] + (i_kv >= MR[2*i_batch] && i_kv < MR[2*i_batch + 1] ? 0.0f : -INFINITY);
            } else {
                const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                dst_base[i_kv] = dst_shared[tid] + __half2float(m_base[i_kv]);
            }
        }
    }

    __syncthreads(); // dst_shared and the q/w shared tiles are reused by the next token
    }
}


// decode: one thread per key, no cross-thread reduction. Bit-identical to lightning_indexer_kernel_vec: there lane l
// sums the 4 dims 4l..4l+3 of a (key, head, token) dot product and the warp adds the lanes in a butterfly
// (xor 16, 8, 4, 2, 1); lane 0's result is the tree over the 32 lane sums visited in 5-bit reversed order, where each
// merge adds the earlier subtree to the later one, so a 5-deep stack per (token, head) reproduces it exactly
static constexpr __device__ int li_bitrev5(const int j) {
    return ((j & 1) << 4) | ((j & 2) << 2) | (j & 4) | ((j & 8) >> 2) | ((j & 16) >> 4);
}

template <int N_HEAD, int NB_MAX, ggml_type TYPE_K>
__launch_bounds__(256)
static __global__ void lightning_indexer_kernel_key(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        const int n_batch, const int64_t n_kv,
        const size_t nb1, const size_t nbq1, const size_t nbq2, const size_t nbk2, const size_t nbw1, const size_t nbm1,
        const int32_t * KI, const int32_t * MR, const bool li_key_vec_load) {
    constexpr int N_EMBD = 128;
    static_assert(N_EMBD == 32*4, "one float4 per lane of the vector kernel");

    __shared__ float4 q_sh[NB_MAX][N_HEAD][N_EMBD/4];
    __shared__ float  w_sh[NB_MAX][N_HEAD];

    const int tid = threadIdx.x;
    for (int i = tid; i < n_batch*N_HEAD*(N_EMBD/4); i += blockDim.x) {
        const int t = i / (N_HEAD*(N_EMBD/4));
        const int h = (i / (N_EMBD/4)) % N_HEAD;
        const int e = i % (N_EMBD/4);
        q_sh[t][h][e] = *(const float4 *) ((const char *) Q + h*nbq1 + t*nbq2 + e*sizeof(float4));
    }
    if (tid < n_batch*N_HEAD) {
        w_sh[tid / N_HEAD][tid % N_HEAD] = *(const float *) ((const char *) W + (tid / N_HEAD)*nbw1 + (tid % N_HEAD)*sizeof(float));
    }
    __syncthreads();

    const int64_t i_kv = int64_t(blockIdx.x)*blockDim.x + tid;
    if (i_kv >= n_kv) {
        return;
    }
    const char * k_row = K + (KI ? (int64_t) KI[i_kv] : i_kv)*nbk2;

    float st[NB_MAX][N_HEAD][5];
    float tot[NB_MAX][N_HEAD];

    // q4_0: the 4 blocks of the key (72 bytes, 8-byte aligned in the k-pool cache rows) in 9 vector loads, then the
    // same arithmetic as dequantize_V_q4_0 from registers (d * (q - 8)); GGML_CUDA_LI_KEY_VEC_LOAD=0 keeps the per-chunk loads
    [[maybe_unused]] uint2 raw[9];
    [[maybe_unused]] const bool vec_load = TYPE_K == GGML_TYPE_Q4_0 && li_key_vec_load && (((uintptr_t) k_row) & 7) == 0;
    if constexpr (TYPE_K == GGML_TYPE_Q4_0) {
        if (vec_load) {
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                raw[i] = ((const uint2 *) k_row)[i];
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int l = li_bitrev5(j);
        float4 kv;
        if constexpr (TYPE_K == GGML_TYPE_F32) {
            kv = ((const float4 *) k_row)[l];
        } else if constexpr (TYPE_K == GGML_TYPE_Q4_0) {
            if (vec_load) {
                const uint8_t * rb   = (const uint8_t *) raw;
                const int       ib   = (4*l) / QK4_0;
                const int       iqs  = (4*l) % (QK4_0/2);
                const int       sh   = ((4*l) % QK4_0) / (QK4_0/2);
                const uint8_t * blk  = rb + ib*sizeof(block_q4_0);
                const float     d    = __half2float(*(const half *) blk);
                int q = blk[2 + iqs] | (blk[3 + iqs] << 8) | (blk[4 + iqs] << 16) | (blk[5 + iqs] << 24);
                q >>= 4*sh;
                q &= 0x0F0F0F0F;
                q = __vsub4(q, 0x08080808);
                const int8_t * q8 = (const int8_t *) &q;
                kv = make_float4(d * q8[0], d * q8[1], d * q8[2], d * q8[3]);
            } else {
                constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                dequantize_k(k_row, &kv, l*4);
            }
        } else {
            constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
            dequantize_k(k_row, &kv, l*4);
        }
#pragma unroll
        for (int t = 0; t < NB_MAX; ++t) {
#pragma unroll
            for (int h = 0; h < N_HEAD; ++h) {
                const float4 qv = q_sh[t][h][l];
                float cur = 0.0f;
                ggml_cuda_mad(cur, qv.x, kv.x);
                ggml_cuda_mad(cur, qv.y, kv.y);
                ggml_cuda_mad(cur, qv.z, kv.z);
                ggml_cuda_mad(cur, qv.w, kv.w);
#pragma unroll
                for (int b = 0; b < 5; ++b) {
                    if ((j >> b) & 1) {
                        cur = st[t][h][b] + cur;
                    } else {
                        st[t][h][b] = cur;
                        break;
                    }
                }
                if (j == 31) {
                    tot[t][h] = cur;
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < NB_MAX; ++t) {
        if (t < n_batch) {
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < N_HEAD; ++h) {
                float sum = tot[t][h];
                sum = (sum > 0.0f) ? sum : 0.0f;
                score += sum * w_sh[t][h];
            }
            float * dst_row = (float *) ((char *) dst + t*nb1);
            if (MR) {
                // range mask (I32 [2, n_batch]): the same 0 / -inf a dense mask holds
                dst_row[i_kv] = score + (i_kv >= MR[2*t] && i_kv < MR[2*t + 1] ? 0.0f : -INFINITY);
            } else {
                const half * m_row = (const half *) ((const char *) M + t*nbm1);
                dst_row[i_kv] = score + __half2float(m_row[i_kv]);
            }
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        const int32_t * KI // optional rows of K (ggml_lightning_indexer_idx)
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (KI ? (int64_t) KI[start_kv + r] : (int64_t) (start_kv + r))*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = score[j] + __half2float(m_base[i_kv]);
        }
    }
}

// lightning_indexer_kernel_tile with a range mask (I32 [2, n_batch], 4 heads of 128, one stream): a block takes
// TOK_PB tokens (the tokens of one sequence in a decode ubatch) and a key tile skips the scores when it is outside the
// ranges of all its tokens, so each token pays only for the pools of its own sequence. Every (token, key) score uses
// the arithmetic of lightning_indexer_kernel_tile in the same order, so the result is bit-identical to it with the
// equivalent F16 mask (0 inside the range, -inf outside)
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int TOK_PB, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile_rng(
        const float * Q, const char * K, const float * W, const int32_t * MR, float * dst,
        const int64_t n_batch, const int64_t n_kv,
        const size_t nb1, const size_t nbq1, const size_t nbq2, const size_t nbk2, const size_t nbw1,
        const int32_t * KI) {
    constexpr int N_EMBD            = 128;
    constexpr int N_HEAD            = 4;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOK_PB;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOK_PB == 0, "threads must cover the token tile");
    static_assert(KEY_LANES % WARP_SIZE == 0, "a warp shares its token");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOK_PB;

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;
    const int i_batch = start_batch + tl;

    // union of the ranges of the block's tokens
    int lo_u = 0x7fffffff;
    int hi_u = -0x7fffffff - 1;
#pragma unroll
    for (int r = 0; r < TOK_PB; ++r) {
        if (start_batch + r < n_batch) {
            lo_u = min(lo_u, MR[2*(start_batch + r) + 0]);
            hi_u = max(hi_u, MR[2*(start_batch + r) + 1]);
        }
    }
    if (start_kv >= hi_u || start_kv + K_VECS_PER_BLOCK <= lo_u) {
        if (i_batch < n_batch) {
            float * dst_base = (float *) ((char *) dst + i_batch*nb1);
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                const int i_kv = start_kv + kl + j*KEY_LANES;
                if (i_kv < n_kv) {
                    dst_base[i_kv] = -INFINITY;
                }
            }
        }
        return;
    }

    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOK_PB][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOK_PB];

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (KI ? (int64_t) KI[start_kv + r] : (int64_t) (start_kv + r))*nbk2;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    if (tid < N_HEAD * TOK_PB) {
        const int h = tid / TOK_PB;
        const int r = tid % TOK_PB;
        w_shared[h][r] = start_batch + r < n_batch ? ((const float *) ((const char *) W + (start_batch + r)*nbw1))[h] : 0.0f;
    }

    // a token whose range misses the tile skips the products (warp-uniform: a warp holds one token)
    const bool live = i_batch < n_batch && start_kv < MR[2*i_batch + 1] && start_kv + K_VECS_PER_BLOCK > MR[2*i_batch];

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        if (h0 > 0) {
            __syncthreads();
        }

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOK_PB * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOK_PB * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOK_PB;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        if (live) {
#pragma unroll 8
            for (int c = 0; c < N_EMBD_H2; ++c) {
                float2 k_val[KEYS_PER_THREAD];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
                }
#pragma unroll
                for (int h = 0; h < HEADS_PER_PASS; ++h) {
                    const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                        qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                        qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                    }
                }
            }
        }
    }

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    if (i_batch >= n_batch) {
        return;
    }

    const int lo = MR[2*i_batch + 0];
    const int hi = MR[2*i_batch + 1];
    float * dst_base = (float *) ((char *) dst + i_batch*nb1);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = score[j] + (i_kv >= lo && i_kv < hi ? 0.0f : -INFINITY);
        }
    }
}


// mask value of (token row, key): F16 rows, or an I32 [2, n_batch] range [lo, hi) of visible keys (0 inside, -inf outside)
static __device__ __forceinline__ float li_mask_value(const half * M, const size_t nbm1, const bool range, const int64_t t, const int64_t kv) {
    if (range) {
        const int32_t * r = (const int32_t *) M + 2*t;
        return kv >= r[0] && kv < r[1] ? 0.0f : -INFINITY;
    }
    return __half2float(((const half *) ((const char *) M + t*nbm1))[kv]);
}

// prompt, 4 heads: the tile kernel with register blocking, each thread owns TT tokens x KT keys of every head and the
// block stages KV_PB keys for TOK_PB tokens in dynamic shared memory. Bit-identical to lightning_indexer_kernel_tile:
// the keys are staged in half the same way, and every (token, head, key) product sums over c = 0..63 (x then y) with
// fmaf, the heads in order
template <int TT, int KT, int TOK_PB, int KV_PB, ggml_type TYPE_K>
__launch_bounds__((TOK_PB/TT)*(KV_PB/KT))
static __global__ void lightning_indexer_kernel_tile2(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        const int64_t n_batch, const int64_t n_kv,
        const size_t nb1, const size_t nbq1, const size_t nbq2, const size_t nbk2, const size_t nbw1, const size_t nbm1,
        const int32_t * KI, const bool range) {
    constexpr int N_HEAD = 4;
    constexpr int N_EMBD = 128;
    constexpr int H2     = N_EMBD/2;
    constexpr int NT     = (TOK_PB/TT)*(KV_PB/KT);
    constexpr int KL     = KV_PB/KT; // key lanes, a warp shares its tokens

    extern __shared__ char li_smem[];
    // key rows padded to H2 + 2 half2: 8-byte aligned for the paired loads, consecutive rows 2 banks apart
    half2  (*k_sh)[H2 + 2]      = (half2  (*)[H2 + 2])      li_smem;
    float2 (*q_sh)[TOK_PB][H2]  = (float2 (*)[TOK_PB][H2]) (li_smem + sizeof(half2)*KV_PB*(H2 + 2));
    float  (*w_sh)[TOK_PB]      = (float  (*)[TOK_PB])     (li_smem + sizeof(half2)*KV_PB*(H2 + 2) + sizeof(float2)*N_HEAD*TOK_PB*H2);

    const int     tid         = threadIdx.x;
    const int64_t start_kv    = int64_t(blockIdx.x)*KV_PB;
    const int64_t start_batch = int64_t(blockIdx.y)*TOK_PB;

    for (int i = tid; i < KV_PB*(N_EMBD/4); i += NT) {
        const int r  = i / (N_EMBD/4);
        const int c4 = i % (N_EMBD/4);
        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (KI ? (int64_t) KI[start_kv + r] : (int64_t) (start_kv + r))*nbk2;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4*4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }
        k_sh[r][2*c4 + 0] = lo;
        k_sh[r][2*c4 + 1] = hi;
    }
    for (int i = tid; i < N_HEAD*TOK_PB; i += NT) {
        const int h = i / TOK_PB;
        const int r = i % TOK_PB;
        w_sh[h][r] = start_batch + r < n_batch ? ((const float *) ((const char *) W + (start_batch + r)*nbw1))[h] : 0.0f;
    }
    for (int i = tid; i < N_HEAD*TOK_PB*(N_EMBD/4); i += NT) {
        const int h  = i / (TOK_PB*(N_EMBD/4));
        const int r  = i / (N_EMBD/4) % TOK_PB;
        const int c4 = i % (N_EMBD/4);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (start_batch + r < n_batch) {
            v = *(const float4 *) ((const char *) Q + h*nbq1 + (start_batch + r)*nbq2 + c4*sizeof(float4));
        }
        q_sh[h][r][2*c4 + 0] = make_float2(v.x, v.y);
        q_sh[h][r][2*c4 + 1] = make_float2(v.z, v.w);
    }
    __syncthreads();

    const int kl = tid % KL;
    const int tl = tid / KL;

    float qk[N_HEAD][TT][KT];
#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int i = 0; i < TT; ++i) {
#pragma unroll
            for (int j = 0; j < KT; ++j) {
                qk[h][i][j] = 0.0f;
            }
        }
    }

    // two columns per step (paired shared loads), the products of each accumulator in the same order: c.x, c.y, c+1.x, c+1.y
#pragma unroll 2
    for (int c = 0; c < H2; c += 2) {
        float2 kv0[KT];
        float2 kv1[KT];
#pragma unroll
        for (int j = 0; j < KT; ++j) {
            const uint2 raw = *(const uint2 *) &k_sh[kl + j*KL][c];
            kv0[j] = __half22float2(*(const half2 *) &raw.x);
            kv1[j] = __half22float2(*(const half2 *) &raw.y);
        }
#pragma unroll
        for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
            for (int i = 0; i < TT; ++i) {
                const float4 qv = *(const float4 *) &q_sh[h][tl*TT + i][c];
#pragma unroll
                for (int j = 0; j < KT; ++j) {
                    qk[h][i][j] = fmaf(kv0[j].x, qv.x, qk[h][i][j]);
                    qk[h][i][j] = fmaf(kv0[j].y, qv.y, qk[h][i][j]);
                    qk[h][i][j] = fmaf(kv1[j].x, qv.z, qk[h][i][j]);
                    qk[h][i][j] = fmaf(kv1[j].y, qv.w, qk[h][i][j]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < TT; ++i) {
        const int     r       = tl*TT + i;
        const int64_t i_batch = start_batch + r;
        if (i_batch >= n_batch) {
            break;
        }
        float * dst_base = (float *) ((char *) dst + i_batch*nb1);
#pragma unroll
        for (int j = 0; j < KT; ++j) {
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < N_HEAD; ++h) {
                score += fmaxf(qk[h][i][j], 0.0f) * w_sh[h][r];
            }
            const int64_t i_kv = start_kv + kl + j*KL;
            if (i_kv < n_kv) {
                dst_base[i_kv] = score + li_mask_value(M, nbm1, range, i_batch, i_kv);
            }
        }
    }
}

// prompt, 4 heads, q4_0 keys: int8 tensor cores (as the FP8 indexer kernels of DeepGEMM fp8_mqa_logits). The queries are
// quantized to int8 per block of 32 (q8_1 style, f32 scale), the q4_0 keys enter exactly: one m16n8k32 s8 mma per q4_0
// block, the 4 low and 4 high nibbles of 4 consecutive bytes are the two B registers. The block scales apply in f32 after
// each mma, then ReLU, the head weights and the mask as in the other kernels. Not bit-identical to them (quantized q,
// exact keys in place of half; QA at 977K 25/0/0, prefill 977K +17 %), GGML_CUDA_LI_I8MMA=0 turns it off.
static __global__ void lightning_indexer_quantize_q_i8(const float * Q, int8_t * qi, float * qd, const int64_t n_batch,
        const int64_t n_rows_pad, const size_t nbq1, const size_t nbq2) {
    // one thread per (row = token*4 + head, block of 32)
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= n_rows_pad*4) {
        return;
    }
    const int64_t row = i / 4;
    const int     b   = i % 4;
    const int64_t t   = row / 4;
    const int     h   = row % 4;
    int8_t * out = qi + row*128 + b*32;
    if (t >= n_batch) {
        for (int j = 0; j < 32; ++j) {
            out[j] = 0;
        }
        qd[row*4 + b] = 0.0f;
        return;
    }
    const float * x = (const float *) ((const char *) Q + h*nbq1 + t*nbq2) + b*32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        amax = fmaxf(amax, fabsf(x[j]));
    }
    const float d  = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f/d : 0.0f;
    for (int j = 0; j < 32; ++j) {
        out[j] = (int8_t) roundf(x[j]*id);
    }
    qd[row*4 + b] = d;
}

// Modes of the i8 MMA kernel for the indexer fused with the sampled top-k (ggml_cuda_lightning_indexer_top_k):
// LI_FULL    writes every score (the plain indexer)
// LI_SAMPLE  scores keys 0, kv_stride, 2*kv_stride, ... into a compact dst (the sample the pivot is taken from)
// LI_FILTER  writes only the scores above the pivot of their row and appends their columns to the candidates
// LI_REPAIR  writes the whole rows of the blocks that hold a row outside [k, cap] candidates (the slow selection reads
//            the whole row); the other blocks return at once
// The arithmetic of a score is the same code in every mode, so the scores are bit-identical to the plain indexer.
enum { LI_FULL = 0, LI_SAMPLE = 1, LI_FILTER = 2, LI_REPAIR = 3 };

template <int KV_TILE, int KV_CHUNK, bool STAGED, int MODE = LI_FULL>
__launch_bounds__(128)
static __global__ void lightning_indexer_kernel_i8mma(
        const int8_t * QI, const float * QD, const char * K, const float * W, const half * M, float * dst,
        const int64_t n_batch, const int64_t n_kv,
        const size_t nb1, const size_t nbk2, const size_t nbw1, const size_t nbm1, const int32_t * KI, const bool range,
        const int64_t kv_stride = 1, top_k_sample_state * st = nullptr, int * cand = nullptr, const int cap = 0,
        const int k_sel = 0, const int slow_every = 0) {
#if defined(TURING_MMA_AVAILABLE) || defined(BLACKWELL_MMA_AVAILABLE) || defined(AMPERE_MMA_AVAILABLE)
    static_assert(MODE == LI_FULL || STAGED, "the fused modes use the staged stores");
    const int64_t kvs = MODE == LI_SAMPLE ? kv_stride : 1;
    if (MODE == LI_REPAIR) {
        bool any = false;
        for (int r = 0; r < 16; ++r) {
            const int64_t t = int64_t(blockIdx.y)*16 + r;
            if (t < n_batch) {
                const int c = st[t].count;
                any = any || c < k_sel || c > cap || (slow_every > 0 && t % slow_every == 0);
            }
        }
        if (!any) {
            return;
        }
    }
    constexpr int ROW_B = 72;                     // q4_0 row of 128: 4 blocks of 18 bytes
    constexpr int ROW_S = ROW_B + 8;              // shared row stride, 8-byte aligned, rows 2 banks apart
    __shared__ __align__(16) char k_sh[KV_TILE*ROW_S];
    // STAGED: the warp's scores of a key tile (4 tokens x KV_TILE keys), written out as float4 rows with the mask
    __shared__ __align__(16) float sc_sh[STAGED ? 4 : 1][4][STAGED ? KV_TILE : 1];

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int g    = lane >> 2;                   // groupID
    const int tq   = lane & 3;                    // thread in group

    const int64_t tok0 = int64_t(blockIdx.y)*16 + warp*4;        // the warp's 4 tokens = 16 rows (token*4 + head)
    const int64_t row0 = tok0*4;

    // LI_FILTER: pivots of the warp's 4 tokens (nothing is above 0xFFFFFFFF)
    uint32_t piv0 = 0xFFFFFFFFu, piv1 = 0xFFFFFFFFu, piv2 = 0xFFFFFFFFu, piv3 = 0xFFFFFFFFu;
    if (MODE == LI_FILTER) {
        if (tok0     < n_batch) { piv0 = st[tok0    ].pivot; }
        if (tok0 + 1 < n_batch) { piv1 = st[tok0 + 1].pivot; }
        if (tok0 + 2 < n_batch) { piv2 = st[tok0 + 2].pivot; }
        if (tok0 + 3 < n_batch) { piv3 = st[tok0 + 3].pivot; }
    }

    // A fragments of the 4 k-blocks and their scales (rows g and g + 8)
    int   a[4][4];
    float sa[4][2];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        a[kb][0] = *(const int *) (QI + (row0 + g    )*128 + kb*32 +      tq*4);
        a[kb][1] = *(const int *) (QI + (row0 + g + 8)*128 + kb*32 +      tq*4);
        a[kb][2] = *(const int *) (QI + (row0 + g    )*128 + kb*32 + 16 + tq*4);
        a[kb][3] = *(const int *) (QI + (row0 + g + 8)*128 + kb*32 + 16 + tq*4);
        sa[kb][0] = QD[(row0 + g    )*4 + kb];
        sa[kb][1] = QD[(row0 + g + 8)*4 + kb];
    }
    // head weights of rows g and g + 8: token tok0 + g/4 (+ 2), head g%4
    const int64_t t_lo = tok0 + g/4;
    const int64_t t_hi = tok0 + g/4 + 2;
    const float w_lo = t_lo < n_batch ? ((const float *) ((const char *) W + t_lo*nbw1))[g % 4] : 0.0f;
    const float w_hi = t_hi < n_batch ? ((const float *) ((const char *) W + t_hi*nbw1))[g % 4] : 0.0f;

    const int64_t kv_chunk0 = int64_t(blockIdx.x)*KV_CHUNK;
    for (int64_t kv0 = kv_chunk0; kv0 < kv_chunk0 + KV_CHUNK && kv0 < n_kv; kv0 += KV_TILE) {
        __syncthreads();
        // stage KV_TILE rows (72 bytes = 9 uint2 each)
        for (int i = threadIdx.x; i < KV_TILE*9; i += 128) {
            const int r = i / 9;
            const int c = i % 9;
            uint2 v = make_uint2(0, 0);
            if (kv0 + r < n_kv) {
                const char * k_row = K + (KI ? (int64_t) KI[(kv0 + r)*kvs] : (kv0 + r)*kvs)*nbk2;
                v = ((const uint2 *) k_row)[c];
            }
            *(uint2 *) (k_sh + r*ROW_S + c*8) = v;
        }
        __syncthreads();

#pragma unroll 2
        for (int nt = 0; nt < KV_TILE/8; ++nt) {
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            const char * kr  = k_sh + (nt*8 + g)*ROW_S;      // B column: key nt*8 + g
            const char * kc0 = k_sh + (nt*8 + tq*2)*ROW_S;   // C columns: keys nt*8 + 2*tq, + 1
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const uint16_t * qs = (const uint16_t *) (kr + kb*18 + 2 + tq*4);
                const uint32_t w4 = (uint32_t) qs[0] | ((uint32_t) qs[1] << 16);
                const int b0 = __vsub4( w4       & 0x0F0F0F0F, 0x08080808);
                const int b1 = __vsub4((w4 >> 4) & 0x0F0F0F0F, 0x08080808);
                int c[4] = { 0, 0, 0, 0 };
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                    : "r"(a[kb][0]), "r"(a[kb][1]), "r"(a[kb][2]), "r"(a[kb][3]), "r"(b0), "r"(b1));
                const float d0 = __half2float(*(const half *) (kc0         + kb*18));
                const float d1 = __half2float(*(const half *) (kc0 + ROW_S + kb*18));
                acc[0] += (float) c[0]*(sa[kb][0]*d0);
                acc[1] += (float) c[1]*(sa[kb][0]*d1);
                acc[2] += (float) c[2]*(sa[kb][1]*d0);
                acc[3] += (float) c[3]*(sa[kb][1]*d1);
            }
            // ReLU and head weights, then the 4 heads of a token (lanes 4 and 8 apart)
            float s0 = fmaxf(acc[0], 0.0f)*w_lo;
            float s1 = fmaxf(acc[1], 0.0f)*w_lo;
            float s2 = fmaxf(acc[2], 0.0f)*w_hi;
            float s3 = fmaxf(acc[3], 0.0f)*w_hi;
#pragma unroll
            for (int o = 4; o <= 8; o <<= 1) {
                s0 += __shfl_xor_sync(0xFFFFFFFF, s0, o);
                s1 += __shfl_xor_sync(0xFFFFFFFF, s1, o);
                s2 += __shfl_xor_sync(0xFFFFFFFF, s2, o);
                s3 += __shfl_xor_sync(0xFFFFFFFF, s3, o);
            }
            if (STAGED) {
                if ((g & 3) == 0) {
                    sc_sh[warp][g/4    ][nt*8 + tq*2    ] = s0;
                    sc_sh[warp][g/4    ][nt*8 + tq*2 + 1] = s1;
                    sc_sh[warp][g/4 + 2][nt*8 + tq*2    ] = s2;
                    sc_sh[warp][g/4 + 2][nt*8 + tq*2 + 1] = s3;
                }
            } else if ((g & 3) == 0) {
                const int64_t kv = kv0 + nt*8 + tq*2;
                if (t_lo < n_batch) {
                    float * o = (float *) ((char *) dst + t_lo*nb1);
                    if (kv     < n_kv) { o[kv    ] = s0 + li_mask_value(M, nbm1, range, t_lo, kv    ); }
                    if (kv + 1 < n_kv) { o[kv + 1] = s1 + li_mask_value(M, nbm1, range, t_lo, kv + 1); }
                }
                if (t_hi < n_batch) {
                    float * o = (float *) ((char *) dst + t_hi*nb1);
                    if (kv     < n_kv) { o[kv    ] = s2 + li_mask_value(M, nbm1, range, t_hi, kv    ); }
                    if (kv + 1 < n_kv) { o[kv + 1] = s3 + li_mask_value(M, nbm1, range, t_hi, kv + 1); }
                }
            }
        }
        if (STAGED) {
            __syncwarp();
            // 4 rows of KV_TILE floats: float4 stores and 4-half mask loads (the launcher checks the alignment)
            for (int i = lane; i < 4*(KV_TILE/4); i += 32) {
                const int     r  = i / (KV_TILE/4);
                const int     c4 = i % (KV_TILE/4);
                const int64_t t  = tok0 + r;
                const int64_t kv = kv0 + c4*4;
                if (t >= n_batch || kv >= n_kv) {
                    continue;
                }
                float      * o = (float *) ((char *) dst + t*nb1) + kv;
                const float4 v = *(const float4 *) &sc_sh[warp][r][c4*4];
                float mv[4] = { v.x, v.y, v.z, v.w };
                if (range) {
                    const int32_t lo = ((const int32_t *) M)[2*t + 0];
                    const int32_t hi = ((const int32_t *) M)[2*t + 1];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        mv[j] = mv[j] + ((kv + j)*kvs >= lo && (kv + j)*kvs < hi ? 0.0f : -INFINITY);
                    }
                } else if (MODE != LI_SAMPLE && kv + 4 <= n_kv) {
                    const half * m = (const half *) ((const char *) M + t*nbm1) + kv;
                    const uint2  mr = *(const uint2 *) m;
                    const float2 m01 = __half22float2(*(const half2 *) &mr.x);
                    const float2 m23 = __half22float2(*(const half2 *) &mr.y);
                    mv[0] = mv[0] + m01.x;
                    mv[1] = mv[1] + m01.y;
                    mv[2] = mv[2] + m23.x;
                    mv[3] = mv[3] + m23.y;
                } else {
                    const half * m = (const half *) ((const char *) M + t*nbm1);
                    for (int j = 0; j < 4 && kv + j < n_kv; ++j) {
                        mv[j] = mv[j] + __half2float(m[(kv + j)*kvs]);
                    }
                }
                if (MODE == LI_FILTER) {
                    const uint32_t piv = r == 0 ? piv0 : r == 1 ? piv1 : r == 2 ? piv2 : piv3;
                    for (int j = 0; j < 4 && kv + j < n_kv; ++j) {
                        if (top_k_float_to_ordered(mv[j]) > piv) {
                            const int pos = atomicAdd(&st[t].count, 1);
                            if (pos < cap) {
                                cand[(size_t) t*cap + pos] = (int) (kv + j);
                            }
                            o[j] = mv[j];
                        }
                    }
                } else if (kv + 4 <= n_kv) {
                    *(float4 *) o = make_float4(mv[0], mv[1], mv[2], mv[3]);
                } else {
                    for (int j = 0; j < 4 && kv + j < n_kv; ++j) {
                        o[j] = mv[j];
                    }
                }
            }
            __syncwarp();
        }
    }
#else
    GGML_UNUSED_VARS(QI, QD, K, W, M, dst, n_batch, n_kv, nb1, nbk2, nbw1, nbm1, KI, kv_stride, st, cand, cap, k_sel, slow_every);
    NO_DEVICE_CODE;
#endif
}

static int ggml_cuda_li_i8mma() {
    // 0 off, 1 direct stores, 2 (default) stores staged through shared memory when the rows are aligned
    static const int v = [] { const char * e = getenv("GGML_CUDA_LI_I8MMA"); return e ? atoi(e) : 2; }();
    return v;
}

// request of ggml_cuda_lightning_indexer_top_k, taken by the i8 MMA path when it applies
struct li_top_k_fuse {
    const ggml_cuda_top_k_sample_plan * plan;
    int * top_k_d;
    int   k;
    bool  done;
};
static thread_local li_top_k_fuse * li_fuse = nullptr;

static void lightning_indexer_i8mma_launch(ggml_backend_cuda_context & ctx, const float * q_d, const char * k_d, const float * w_d,
        const half * m_d, float * dst_d, int64_t n_batch, int64_t n_kv, size_t nb1, size_t nbq1, size_t nbq2, size_t nbk2,
        size_t nbw1, size_t nbm1, const int32_t * ki_d, bool range) {
    constexpr int KV_TILE  = 64;
    constexpr int KV_CHUNK = 512;
    const int64_t n_tok_pad  = (n_batch + 15)/16*16;
    const int64_t n_rows_pad = n_tok_pad*4;
    ggml_cuda_pool_alloc<int8_t> qi(ctx.pool(), n_rows_pad*128);
    ggml_cuda_pool_alloc<float>  qd(ctx.pool(), n_rows_pad*4);
    {
        const int64_t n = n_rows_pad*4;
        lightning_indexer_quantize_q_i8<<<(n + 255)/256, 256, 0, ctx.stream()>>>(q_d, qi.get(), qd.get(), n_batch, n_rows_pad, nbq1, nbq2);
    }
    const dim3 grid((n_kv + KV_CHUNK - 1)/KV_CHUNK, n_tok_pad/16, 1);
    // staged float4 stores need 16-byte dst rows and 8-byte mask rows
    const bool staged = ggml_cuda_li_i8mma() >= 2 && nb1 % 16 == 0 && (uintptr_t) dst_d % 16 == 0 &&
        (range || (nbm1 % 8 == 0 && (uintptr_t) m_d % 8 == 0));
    if (staged && li_fuse != nullptr && nb1 == (size_t) n_kv*sizeof(float)) {
        // indexer fused with the sampled top-k: the score matrix is neither written whole nor read whole
        const ggml_cuda_top_k_sample_plan & p = *li_fuse->plan;
        const int pitch = (p.m + 3)/4*4;
        ggml_cuda_pool_alloc<float>              sample(ctx.pool(), (size_t) n_batch*pitch);
        ggml_cuda_pool_alloc<top_k_sample_state> st(ctx.pool(), n_batch);
        ggml_cuda_pool_alloc<int>                cand(ctx.pool(), (size_t) n_batch*p.cap);
        if ((uintptr_t) sample.get() % 16 == 0) {
            const dim3 grid_s((p.m + KV_CHUNK - 1)/KV_CHUNK, n_tok_pad/16, 1);
            lightning_indexer_kernel_i8mma<KV_TILE, KV_CHUNK, true, LI_SAMPLE><<<grid_s, 128, 0, ctx.stream()>>>(
                qi.get(), qd.get(), k_d, w_d, m_d, sample.get(), n_batch, p.m, pitch*sizeof(float), nbk2, nbw1, nbm1, ki_d, range,
                p.stride, nullptr, nullptr, 0, 0, 0);
            ggml_cuda_top_k_sample_pivot_launch(sample.get(), pitch, (int) n_batch, p, st.get(), ctx.stream());
            lightning_indexer_kernel_i8mma<KV_TILE, KV_CHUNK, true, LI_FILTER><<<grid, 128, 0, ctx.stream()>>>(
                qi.get(), qd.get(), k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbk2, nbw1, nbm1, ki_d, range,
                1, st.get(), cand.get(), p.cap, li_fuse->k, p.slow_every);
            lightning_indexer_kernel_i8mma<KV_TILE, KV_CHUNK, true, LI_REPAIR><<<grid, 128, 0, ctx.stream()>>>(
                qi.get(), qd.get(), k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbk2, nbw1, nbm1, ki_d, range,
                1, st.get(), cand.get(), p.cap, li_fuse->k, p.slow_every);
            ggml_cuda_top_k_sample_finish_launch(dst_d, li_fuse->top_k_d, st.get(), cand.get(), (int) n_kv, (int) n_batch,
                li_fuse->k, p, ctx.stream());
            li_fuse->done = true;
            return;
        }
    }
    if (staged) {
        lightning_indexer_kernel_i8mma<KV_TILE, KV_CHUNK, true><<<grid, 128, 0, ctx.stream()>>>(
            qi.get(), qd.get(), k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbk2, nbw1, nbm1, ki_d, range);
    } else {
        lightning_indexer_kernel_i8mma<KV_TILE, KV_CHUNK, false><<<grid, 128, 0, ctx.stream()>>>(
            qi.get(), qd.get(), k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbk2, nbw1, nbm1, ki_d, range);
    }
}

template <int TT, int KT, int TOK_PB, int KV_PB, ggml_type TYPE_K>
static void lightning_indexer_tile2_launch(ggml_backend_cuda_context & ctx, const float * q_d, const char * k_d, const float * w_d,
        const half * m_d, float * dst_d, int64_t n_batch, int64_t n_kv, size_t nb1, size_t nbq1, size_t nbq2, size_t nbk2,
        size_t nbw1, size_t nbm1, const int32_t * ki_d, bool range) {
    constexpr int    NT    = (TOK_PB/TT)*(KV_PB/KT);
    constexpr size_t smem  = sizeof(half2)*KV_PB*(128/2 + 2) + sizeof(float2)*4*TOK_PB*(128/2) + sizeof(float)*4*TOK_PB;
    // the dynamic shared memory limit is a per-device function attribute
    static bool attr_set[GGML_CUDA_MAX_DEVICES] = { false };
    const int device = ggml_cuda_get_device();
    if (!attr_set[device]) {
        CUDA_CHECK(cudaFuncSetAttribute(lightning_indexer_kernel_tile2<TT, KT, TOK_PB, KV_PB, TYPE_K>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        attr_set[device] = true;
    }
    const dim3 grid((n_kv + KV_PB - 1)/KV_PB, (n_batch + TOK_PB - 1)/TOK_PB, 1);
    lightning_indexer_kernel_tile2<TT, KT, TOK_PB, KV_PB, TYPE_K><<<grid, NT, smem, ctx.stream()>>>(
        q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1, ki_d, range);
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3                                                                            \
        );                                                                                  \
    } else

#define LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel, n_embd, n_head, K, type_K)     \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3, ki_d, mr_d                                                                \
        );                                                                                  \
    } else

#define LIGHTNING_INDEXER_CASE_TILE(lightning_indexer_kernel, n_embd, n_head, K, type_K)     \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3, ki_d                                                                      \
        );                                                                                  \
    } else

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_I32); // I32: range mask, see ggml_lightning_indexer_idx

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    // optional rows of k (ggml_lightning_indexer_idx): the vector and tile kernels read through them
    const ggml_tensor * ki = dst->src[4];
    const int32_t * ki_d   = ki ? (const int32_t *) ki->data : nullptr;
    const bool      use_ki = ki != nullptr;
    const int n_kv     = use_ki ? ki->ne[0] : k->ne[2];

    // vector kernel: small batches loop over their tokens in one block (each key read once), GGML_CUDA_LI_VEC_BATCH_LOOP=0
    // keeps one block row per token
    // only with enough key blocks to fill the GPU without the token rows (64 keys per block, 4 blocks per SM):
    // at 32K context (8K pools) the token rows win, at 300K (75K pools) the loop
    static const int vec_loop_max = [] { const char * e = getenv("GGML_CUDA_LI_VEC_BATCH_LOOP"); return e ? atoi(e) : 0; }(); // opt-in (=8): measured neutral
    const int64_t vec_loop_min_kv = int64_t(64)*4*ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int vec_grid_y = n_batch <= vec_loop_max && n_kv >= vec_loop_min_kv ? 1 : n_batch;

    static const int tile2_cfg = [] { const char * e = getenv("GGML_CUDA_LI_TILE2"); return e ? atoi(e) : 1; }();

    // decode with 4 heads and up to 2 tokens: the thread-per-key kernel (bit-identical scores), GGML_CUDA_LI_KEY_KERNEL=0\n    // keeps the vector kernel
    static const bool key_kernel = [] { const char * e = getenv("GGML_CUDA_LI_KEY_KERNEL"); return !e || atoi(e) != 0; }();

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    // a range mask (I32 [2, n_batch]) is read by the thread-per-key kernel (decode) and the prompt tile kernels (16+ tokens)
    const bool range = m->type == GGML_TYPE_I32;
    // 3-15 tokens (several decode sequences): the vector kernel (3-7) and lightning_indexer_kernel_tile_rng (8-15)
    GGML_ASSERT(!range || (n_embd == 128 && n_head == 4 && n_stream == 1 && (n_batch <= 2 || (n_batch >= 16 &&
        (k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32)) ||
        (n_batch < 8 && k->type != GGML_TYPE_Q4_1 && k->type != GGML_TYPE_Q5_0 && k->type != GGML_TYPE_Q5_1) ||
        (n_batch < 16 && (k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32)))));
    const int32_t * mr_d = range && n_batch > 2 && n_batch < 16 ? (const int32_t *) m->data : nullptr;

    if (n_embd == 128 && n_head == 64) {
        if (!use_ki && (turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, vec_grid_y, n_stream);

            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if (!use_ki && (turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, vec_grid_y, n_stream);

            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if (!use_ki && (turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, vec_grid_y, n_stream);

            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch >= 16 && n_stream == 1 && k->type == GGML_TYPE_Q4_0 &&
               (m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_I32) && turing_mma_available(cc) && ggml_cuda_li_i8mma()) {
        lightning_indexer_i8mma_launch(ctx, q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1, ki_d, range);
    } else if (n_embd == 128 && n_head == 4 && n_batch >= 16 && n_stream == 1 && tile2_cfg > 0 &&
               (k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32)) {
        // register-blocked tile kernel (bit-identical scores), GGML_CUDA_LI_TILE2: 0 off, 1..3 configurations
        auto run = [&](auto type_tag) {
            constexpr ggml_type T = decltype(type_tag)::value;
            switch (tile2_cfg) {
                case 1:  lightning_indexer_tile2_launch<2, 2, 16,  64, T>(ctx, q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1, ki_d, range); break;
                case 2:  lightning_indexer_tile2_launch<2, 4, 16, 128, T>(ctx, q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1, ki_d, range); break;
                case 3:  lightning_indexer_tile2_launch<4, 2, 32,  64, T>(ctx, q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1, ki_d, range); break;
                case 4:  lightning_indexer_tile2_launch<2, 1, 16,  32, T>(ctx, q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1, ki_d, range); break;
                case 5:  lightning_indexer_tile2_launch<4, 1, 16,  64, T>(ctx, q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1, ki_d, range); break;
                case 6:  lightning_indexer_tile2_launch<1, 2,  8,  64, T>(ctx, q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1, ki_d, range); break;
                case 7:  lightning_indexer_tile2_launch<2, 2,  8,  64, T>(ctx, q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1, ki_d, range); break;
                default: lightning_indexer_tile2_launch<2, 2, 16,  32, T>(ctx, q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1, ki_d, range); break;
            }
        };
        switch (k->type) {
            case GGML_TYPE_Q4_0: run(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{}); break;
            case GGML_TYPE_F16:  run(std::integral_constant<ggml_type, GGML_TYPE_F16>{});  break;
            default:             run(std::integral_constant<ggml_type, GGML_TYPE_F32>{});  break;
        }
    } else if (n_embd == 128 && n_head == 4 && mr_d != nullptr && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // range mask, 8-15 tokens: the scores of lightning_indexer_kernel_tile for the tokens' own ranges only
        constexpr int TOK_PB = 2;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 128;
        const dim3 block(32, WARPS_PER_BLOCK);
        const dim3 grid((n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK, (n_batch + TOK_PB - 1) / TOK_PB, 1);
        auto launch = [&](auto kernel) {
            kernel<<<grid, block, 0, ctx.stream()>>>(q_d, k_d, w_d, mr_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, ki_d);
        };
        switch (k->type) {
            case GGML_TYPE_Q4_0: launch(lightning_indexer_kernel_tile_rng<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, TOK_PB, GGML_TYPE_Q4_0>); break;
            case GGML_TYPE_Q8_0: launch(lightning_indexer_kernel_tile_rng<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, TOK_PB, GGML_TYPE_Q8_0>); break;
            case GGML_TYPE_F16:  launch(lightning_indexer_kernel_tile_rng<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, TOK_PB, GGML_TYPE_F16>);  break;
            case GGML_TYPE_F32:  launch(lightning_indexer_kernel_tile_rng<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, TOK_PB, GGML_TYPE_F32>);  break;
            default: GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE_TILE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE_TILE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE_TILE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE_TILE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE_TILE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE_TILE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE_TILE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE_TILE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4 && n_batch <= 2 && n_stream == 1 && (key_kernel || m->type == GGML_TYPE_I32) && k->type != GGML_TYPE_Q4_1 &&
               k->type != GGML_TYPE_Q5_0 && k->type != GGML_TYPE_Q5_1) {
        const dim3 block(256, 1, 1);
        const dim3 grid((n_kv + 255)/256, 1, 1);
        auto launch_key = [&](auto kernel) {
            static const bool vec_load = [] { const char * e = getenv("GGML_CUDA_LI_KEY_VEC_LOAD"); return !e || atoi(e) != 0; }();
            kernel<<<grid, block, 0, ctx.stream()>>>(q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nb1, nbq1, nbq2, nbk2, nbw1, nbm1, ki_d,
                m->type == GGML_TYPE_I32 ? (const int32_t *) m->data : nullptr, vec_load && nbk2 % 8 == 0);
        };
        switch (k->type) {
            case GGML_TYPE_Q4_0: launch_key(lightning_indexer_kernel_key<4, 2, GGML_TYPE_Q4_0>); break;
            case GGML_TYPE_Q8_0: launch_key(lightning_indexer_kernel_key<4, 2, GGML_TYPE_Q8_0>); break;
            case GGML_TYPE_F16:  launch_key(lightning_indexer_kernel_key<4, 2, GGML_TYPE_F16>);  break;
            case GGML_TYPE_BF16: launch_key(lightning_indexer_kernel_key<4, 2, GGML_TYPE_BF16>); break;
            case GGML_TYPE_F32:  launch_key(lightning_indexer_kernel_key<4, 2, GGML_TYPE_F32>);  break;
            default: GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, vec_grid_y, n_stream);

        LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE_VEC(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    // range masks: decode (thread-per-key kernel) and prompts of 16+ tokens (int8 tensor-core and tile kernels)
    if (m->type == GGML_TYPE_I32) {
        if (neq1 != 4 || neq3 != 1) {
            return false;
        }
        if (neq2 <= 2 && (k->type == GGML_TYPE_Q4_1 || k->type == GGML_TYPE_Q5_0 || k->type == GGML_TYPE_Q5_1)) {
            return false;
        }
        if (neq2 > 2 && neq2 < 8 && (k->type == GGML_TYPE_Q4_1 || k->type == GGML_TYPE_Q5_0 || k->type == GGML_TYPE_Q5_1)) {
            return false;
        }
        if (neq2 >= 8 && neq2 < 16 && k->type != GGML_TYPE_Q4_0 && k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) {
            return false;
        }
        if (neq2 >= 16 && k->type != GGML_TYPE_Q4_0 && k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) {
            return false;
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}

// GGML_CUDA_LI_TOPK_FUSE=1: the indexer (dst) and the TOP_K of its scores (top_k) in one pass, when the i8 MMA indexer
// and the sampled top-k (GGML_CUDA_TOP_K_SAMPLE=1) both apply. The plain pair writes the [n_pool, n_tokens] score
// matrix and the top-k filter reads it back (both bound by VRAM traffic); here the scores of the sample columns give
// the pivot of each row and the full pass emits the candidates directly. The selection and the scores at the picked
// columns (what the consumers of the score matrix read) are the same; the rest of the matrix is left unwritten.
// Returns 1 when both nodes are done, -1 when the indexer ran alone (the caller still computes the TOP_K), 0 when
// nothing was done.
int ggml_cuda_lightning_indexer_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * top_k) {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_LI_TOPK_FUSE"); return e && atoi(e) != 0; }();
    if (!enabled || dst->type != GGML_TYPE_F32 || top_k->type != GGML_TYPE_I32 || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(top_k) || top_k->ne[1] != dst->ne[1] || ggml_nrows(top_k) != ggml_nrows(dst)) {
        return 0;
    }
    ggml_cuda_top_k_sample_plan plan;
    if (!ggml_cuda_top_k_sample_get_plan(dst->ne[0], ggml_nrows(dst), top_k->ne[0], plan)) {
        return 0;
    }
    li_top_k_fuse f = { &plan, (int *) top_k->data, (int) top_k->ne[0], false };
    li_fuse = &f;
    ggml_cuda_lightning_indexer(ctx, dst);
    li_fuse = nullptr;
    return f.done ? 1 : -1;
}
