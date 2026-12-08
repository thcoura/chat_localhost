#include "internal-ops.cuh"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// --- split top-k: each device ranks a slice of the columns, the candidates are exchanged and merged ---
//
// ggml_internal_topk_pack: the candidates of one device in the layout shared by all devices
//   src[0] top   I32 [k, nt]      local picks (rows of this device's slice of the scores), any order
//   src[1] score F32 [n_loc, nt]  scores of the slice
//   src[2] ids   I32 [n_loc]      global column of each row of the slice
//   src[3] slot  I32 [1]          which block of k rows of dst belongs to this device
//   dst          F32 [n_c, nt, 2] n_c a multiple of k; rows [slot*k, slot*k + k) hold (score, id), the others 0, so
//                                 the sum over the devices is the union of the candidates and it is exact in F32
static __global__ void topk_pack_f32(
        const int32_t * top, const float * score, const int32_t * ids, const int32_t * slot,
        float * dst, const int k, const int n_c, const int64_t n_loc, const int64_t nt) {
    const int64_t e = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (e >= (int64_t) n_c*nt) {
        return;
    }
    const int     i = (int) (e % n_c);
    const int64_t t = e / n_c;
    float s  = 0.0f;
    float id = 0.0f;
    const int r = i - slot[0]*k;
    if (r >= 0 && r < k) {
        const int32_t p = top[r + t*k];
        if (p >= 0 && p < n_loc) {
            s  = score[p + t*n_loc];
            id = (float) ids[p];
        } else {
            s  = -INFINITY;
        }
    }
    dst[e]                    = s;
    dst[e + (int64_t) n_c*nt] = id;
}

static bool ggml_cuda_internal_topk_pack_supported(const ggml_tensor * op) {
    const ggml_tensor * top   = op->src[0];
    const ggml_tensor * score = op->src[1];
    const ggml_tensor * ids   = op->src[2];
    const ggml_tensor * slot  = op->src[3];
    return top != nullptr && score != nullptr && ids != nullptr && slot != nullptr &&
        top->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
        slot->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(top) && ggml_is_contiguous(score) && ggml_is_contiguous(ids) && ggml_is_contiguous(op) &&
        top->ne[2] == 1 && top->ne[3] == 1 && score->ne[2] == 1 && score->ne[3] == 1 &&
        top->ne[1] == score->ne[1] && ids->ne[0] == score->ne[0] && ids->ne[0] < (1 << 24) &&
        op->ne[1] == top->ne[1] && op->ne[2] == 2 && op->ne[3] == 1 &&
        top->ne[0] > 0 && op->ne[0] % top->ne[0] == 0 && op->ne[0] <= INT_MAX;
}

static void ggml_cuda_internal_topk_pack(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top   = dst->src[0];
    const ggml_tensor * score = dst->src[1];
    const ggml_tensor * ids   = dst->src[2];
    const ggml_tensor * slot  = dst->src[3];

    const int     k   = (int) top->ne[0];
    const int     n_c = (int) dst->ne[0];
    const int64_t nt  = dst->ne[1];
    const int64_t n   = (int64_t) n_c*nt;

    topk_pack_f32<<<(n + 255)/256, 256, 0, ctx.stream()>>>(
        (const int32_t *) top->data, (const float *) score->data, (const int32_t *) ids->data, (const int32_t *) slot->data,
        (float *) dst->data, k, n_c, score->ne[0], nt);
}

// ggml_internal_topk_merge: the k best candidates of each token, by score (descending) and then by id (ascending,
// the tie rule of ggml_top_k over the whole row: the lowest column wins)
//   src[0] cand F32 [n_c, nt, 2]  (score, id), the sum of the ggml_internal_topk_pack of every device
//   dst         I32 [k, nt]       ids in rank order; -1 for a candidate whose score is -inf (a masked column)
// one block per token, bitonic sort of the 64-bit keys (ordered score | ~id) in shared memory
static __device__ __forceinline__ uint32_t topk_merge_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

static __global__ void topk_merge_i32(const float * cand, int32_t * dst, const int n_c, const int k, const int n_sort, const int64_t nt) {
    extern __shared__ uint64_t key[];

    const int64_t t   = blockIdx.x;
    const int     tid = threadIdx.x;
    const int     bd  = blockDim.x;

    const float * score = cand + t*n_c;
    const float * id    = cand + t*n_c + (int64_t) n_c*nt;

    for (int i = tid; i < n_sort; i += bd) {
        uint64_t v = 0; // below every candidate
        if (i < n_c) {
            // +0.0f: -0.0f and 0.0f are the same score (the sum over the devices does not keep the sign of zero)
            v = ((uint64_t) topk_merge_ordered(score[i] + 0.0f) << 32) | (uint32_t) ~((uint32_t) id[i]);
        }
        key[i] = v;
    }
    __syncthreads();

    for (int size = 2; size <= n_sort; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int p = tid; p < (n_sort >> 1); p += bd) {
                const int lo = 2*stride*(p/stride) + (p % stride);
                const int hi = lo + stride;
                const uint64_t a = key[lo];
                const uint64_t b = key[hi];
                const bool desc = ((lo/size) & 1) == 0;
                if (desc ? a < b : a > b) {
                    key[lo] = b;
                    key[hi] = a;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t dead = topk_merge_ordered(-INFINITY);
    for (int i = tid; i < k; i += bd) {
        const uint64_t v = key[i];
        dst[i + t*k] = (uint32_t) (v >> 32) > dead ? (int32_t) ~((uint32_t) v) : -1;
    }
}

static int ggml_cuda_internal_topk_merge_n_sort(const int64_t n_c) {
    int n_sort = 2;
    while (n_sort < n_c) {
        n_sort <<= 1;
    }
    return n_sort;
}

static bool ggml_cuda_internal_topk_merge_supported(const ggml_tensor * op) {
    const ggml_tensor * cand = op->src[0];
    return cand != nullptr && cand->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
        ggml_is_contiguous(cand) && ggml_is_contiguous(op) &&
        cand->ne[2] == 2 && cand->ne[3] == 1 && op->ne[2] == 1 && op->ne[3] == 1 &&
        op->ne[1] == cand->ne[1] && op->ne[0] > 0 && op->ne[0] <= cand->ne[0] && cand->ne[0] <= 4096 &&
        cand->ne[1] <= INT_MAX;
}

static void ggml_cuda_internal_topk_merge(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * cand = dst->src[0];

    const int     n_c    = (int) cand->ne[0];
    const int     k      = (int) dst->ne[0];
    const int64_t nt     = dst->ne[1];
    const int     n_sort = ggml_cuda_internal_topk_merge_n_sort(n_c);
    const int     bd     = n_sort/2 < 1024 ? (n_sort/2 < 32 ? 32 : n_sort/2) : 1024;

    topk_merge_i32<<<nt, bd, (size_t) n_sort*sizeof(uint64_t), ctx.stream()>>>(
        (const float *) cand->data, (int32_t *) dst->data, n_c, k, n_sort, nt);
}

// ggml_internal_topk_gather: (score, id) of the local picks of one device, without the layout shared by the devices
//   src[0] top   I32 [k, nt]      local picks, src[1] score F32 [n_loc, nt], src[2] ids I32 [n_loc]
//   dst          F32 [k, nt, 2]
// ggml_internal_topk_place: puts the gathered candidates of a device into its block of the shared layout
//   src[0] cand  F32 [k, nt, 2]   of this device, src[1] slot I32 [1]
//   dst          F32 [n_c, nt, 2] rows [slot*k, slot*k + k) = src[0], the others 0 (see ggml_internal_topk_pack)
// gather + place = pack. Split in two so that the picks of several chunks of tokens can be gathered chunk by chunk
// (one score matrix alive at a time), concatenated, and exchanged between the devices once.
static __global__ void topk_gather_f32(
        const int32_t * top, const float * score, const int32_t * ids, float * dst, const int k, const int64_t n_loc, const int64_t nt) {
    const int64_t e = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (e >= (int64_t) k*nt) {
        return;
    }
    const int64_t t = e / k;
    const int32_t p = top[e];
    float s  = -INFINITY;
    float id = 0.0f;
    if (p >= 0 && p < n_loc) {
        s  = score[p + t*n_loc];
        id = (float) ids[p];
    }
    dst[e]                  = s;
    dst[e + (int64_t) k*nt] = id;
}

static bool ggml_cuda_internal_topk_gather_supported(const ggml_tensor * op) {
    const ggml_tensor * top   = op->src[0];
    const ggml_tensor * score = op->src[1];
    const ggml_tensor * ids   = op->src[2];
    return top != nullptr && score != nullptr && ids != nullptr &&
        top->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(top) && ggml_is_contiguous(score) && ggml_is_contiguous(ids) && ggml_is_contiguous(op) &&
        top->ne[2] == 1 && top->ne[3] == 1 && score->ne[2] == 1 && score->ne[3] == 1 &&
        top->ne[1] == score->ne[1] && ids->ne[0] == score->ne[0] && ids->ne[0] < (1 << 24) &&
        op->ne[0] == top->ne[0] && op->ne[1] == top->ne[1] && op->ne[2] == 2 && op->ne[3] == 1 && top->ne[0] <= INT_MAX;
}

static void ggml_cuda_internal_topk_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top   = dst->src[0];
    const ggml_tensor * score = dst->src[1];
    const ggml_tensor * ids   = dst->src[2];
    const int64_t n = top->ne[0]*top->ne[1];
    topk_gather_f32<<<(n + 255)/256, 256, 0, ctx.stream()>>>(
        (const int32_t *) top->data, (const float *) score->data, (const int32_t *) ids->data, (float *) dst->data,
        (int) top->ne[0], score->ne[0], top->ne[1]);
}

static __global__ void topk_place_f32(const float * src, const int32_t * slot, float * dst, const int k, const int n_c, const int64_t nt) {
    const int64_t e = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (e >= (int64_t) n_c*nt*2) {
        return;
    }
    const int     i = (int) (e % n_c);
    const int64_t t = (e / n_c) % nt;
    const int64_t c = e / ((int64_t) n_c*nt);
    const int     r = i - slot[0]*k;
    dst[e] = r >= 0 && r < k ? src[r + (t + c*nt)*k] : 0.0f;
}

static bool ggml_cuda_internal_topk_place_supported(const ggml_tensor * op) {
    const ggml_tensor * src  = op->src[0];
    const ggml_tensor * slot = op->src[1];
    return src != nullptr && slot != nullptr && src->type == GGML_TYPE_F32 && slot->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src) && ggml_is_contiguous(op) && src->ne[2] == 2 && src->ne[3] == 1 && op->ne[2] == 2 && op->ne[3] == 1 &&
        src->ne[1] == op->ne[1] && src->ne[0] > 0 && op->ne[0] % src->ne[0] == 0 && op->ne[0] <= INT_MAX;
}

static void ggml_cuda_internal_topk_place(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src  = dst->src[0];
    const ggml_tensor * slot = dst->src[1];
    const int64_t n = ggml_nelements(dst);
    topk_place_f32<<<(n + 255)/256, 256, 0, ctx.stream()>>>(
        (const float *) src->data, (const int32_t *) slot->data, (float *) dst->data, (int) src->ne[0], (int) dst->ne[0], dst->ne[1]);
}

// ggml_internal_kpool_seg_gather: the pool list of a ubatch from the persistent per-sequence pool tables (LLAMA_KPOOL_DEVTAB)
//   src[0] table I32 [w, n_rows], one region of rows per sequence
//   src[1] desc  I32 [5 + 3*n_seg]: n_seg, pad kind, a, b, c, then (first table row, rows, first list row) per segment
//   dst          I32 [w, n]: list row r inside a segment is table row (first table row + r - first list row). The rows after
//   the segments are padding, i counted from the first of them: op_params[GGML_INTERNAL_OP_PARAMS + 1] when
//   op_params[GGML_INTERNAL_OP_PARAMS] is 1, else a (kind 0) or a + (b + i) % c (kind 1)
static __global__ void kpool_seg_gather_i32(const int32_t * table, const int32_t * desc, int32_t * dst, const int w, const int64_t n,
        const int pad_const, const int32_t pad_val) {
    const int64_t e = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (e >= (int64_t) w*n) {
        return;
    }
    const int64_t r = e / w;
    const int     k = (int) (e % w);
    const int n_seg = desc[0];
    int64_t end = 0;
    for (int s = 0; s < n_seg; ++s) {
        const int64_t src = desc[5 + 3*s];
        const int64_t len = desc[6 + 3*s];
        const int64_t d0  = desc[7 + 3*s];
        if (r >= d0 && r < d0 + len) {
            dst[e] = table[(src + r - d0)*w + k];
            return;
        }
        end = end > d0 + len ? end : d0 + len;
    }
    if (pad_const) {
        dst[e] = pad_val;
        return;
    }
    const int64_t i = r - end;
    dst[e] = desc[1] == 0 ? desc[2] : desc[2] + (int32_t) ((desc[3] + i) % desc[4]);
}

static bool ggml_cuda_internal_kpool_seg_gather_supported(const ggml_tensor * op) {
    const ggml_tensor * table = op->src[0];
    const ggml_tensor * desc  = op->src[1];
    return table != nullptr && desc != nullptr && table->type == GGML_TYPE_I32 && desc->type == GGML_TYPE_I32 &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(table) && ggml_is_contiguous(desc) && ggml_is_contiguous(op) &&
        table->ne[0] == op->ne[0] && op->ne[2] == 1 && op->ne[3] == 1 && desc->ne[0] >= 5 && (desc->ne[0] - 5) % 3 == 0;
}

static void ggml_cuda_internal_kpool_seg_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * table = dst->src[0];
    const ggml_tensor * desc  = dst->src[1];
    const int64_t n = ggml_nelements(dst);
    kpool_seg_gather_i32<<<(n + 255)/256, 256, 0, ctx.stream()>>>(
        (const int32_t *) table->data, (const int32_t *) desc->data, (int32_t *) dst->data, (int) dst->ne[0], dst->ne[1],
        dst->op_params[GGML_INTERNAL_OP_PARAMS], dst->op_params[GGML_INTERNAL_OP_PARAMS + 1]);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy", ggml_cuda_internal_saxpy_supported, ggml_cuda_internal_saxpy },
    { "ggml_internal_topk_pack",  ggml_cuda_internal_topk_pack_supported,  ggml_cuda_internal_topk_pack  },
    { "ggml_internal_topk_merge", ggml_cuda_internal_topk_merge_supported, ggml_cuda_internal_topk_merge },
    { "ggml_internal_topk_gather", ggml_cuda_internal_topk_gather_supported, ggml_cuda_internal_topk_gather },
    { "ggml_internal_topk_place",  ggml_cuda_internal_topk_place_supported,  ggml_cuda_internal_topk_place  },
    { "ggml_internal_kpool_seg_gather", ggml_cuda_internal_kpool_seg_gather_supported, ggml_cuda_internal_kpool_seg_gather },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
