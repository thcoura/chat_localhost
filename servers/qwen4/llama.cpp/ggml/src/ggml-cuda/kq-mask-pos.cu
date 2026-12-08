#include "kq-mask-pos.cuh"

// dst[c, t, 0, s] = kv_pos[c, s] <= tok_pos[t, s] ? 0 : -inf, two columns per thread (half2 stores).
// grid: x = column pairs, y = token, z = slice
static __global__ void kq_mask_pos_kernel(const int32_t * __restrict__ kv_pos, const int32_t * __restrict__ tok_pos,
        half * __restrict__ dst, const int64_t n_kv, const int64_t n_tps, const int64_t nb1, const int64_t nb3) {
    const int64_t c2 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t t  = blockIdx.y;
    const int64_t s  = blockIdx.z;
    const int64_t c  = 2*c2;
    if (c >= n_kv) {
        return;
    }
    const int32_t   p1 = tok_pos[s*n_tps + t];
    const int32_t * p0 = kv_pos + s*n_kv;
    half * d = (half *) ((char *) dst + t*nb1 + s*nb3);
    const half keep = __float2half(0.0f);
    const half drop = __float2half(-INFINITY);
    if (c + 1 < n_kv) {
        const int2 pp = make_int2(p0[c], p0[c + 1]);
        reinterpret_cast<half2 *>(d)[c2] = make_half2(pp.x <= p1 ? keep : drop, pp.y <= p1 ? keep : drop);
    } else {
        d[c] = p0[c] <= p1 ? keep : drop;
    }
}

void ggml_cuda_op_kq_mask_pos(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * kv_pos  = dst->src[0];
    const ggml_tensor * tok_pos = dst->src[1];
    GGML_ASSERT(dst->type == GGML_TYPE_F16 && kv_pos->type == GGML_TYPE_I32 && tok_pos->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->nb[0] == sizeof(half) && dst->nb[1] % sizeof(half2) == 0);

    const int64_t n_kv  = dst->ne[0];
    const int64_t n_tps = dst->ne[1];
    const int64_t n_sl  = dst->ne[3];
    GGML_ASSERT(n_tps <= 65535 && n_sl <= 65535);

    const int nth = 256;
    const dim3 grid((unsigned) ((n_kv/2 + 1 + nth - 1)/nth), (unsigned) n_tps, (unsigned) n_sl);
    kq_mask_pos_kernel<<<grid, nth, 0, ctx.stream()>>>((const int32_t *) kv_pos->data, (const int32_t *) tok_pos->data,
        (half *) dst->data, n_kv, n_tps, dst->nb[1], dst->nb[3]);
    CUDA_CHECK(cudaGetLastError());
}
