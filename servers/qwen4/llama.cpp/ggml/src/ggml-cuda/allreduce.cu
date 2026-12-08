#include <vector>
#include <string>
#include <map>
#include "allreduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "addr-trace.cuh"

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on two GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to arrival_mine; spin until
//                          arrival_other == token.
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token,
        int64_t                     spin_max,
        int *                       spin_fault) {

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system(); // make our signal visible system-wide

        int64_t spins = 0;
        while (ggml_cuda_ar_signal_get(other_slot) != token) {
            // GGML_CUDA_AR_SPIN_MAX: the peer never signalled this token. An endless spin here leaves the host in
            // cudaStreamSynchronize and the device busy with a kernel the driver may fail to stop (seen: Xid 109 on
            // exit, the device then needs a reset). The store through spin_fault (the null page) raises an MMU fault
            // instead: the host gets an illegal memory access and, when enabled, a GPU core dump of this kernel.
            if (spin_max > 0 && ++spins >= spin_max) {
                ggml_cuda_ar_signal_set(spin_fault, token);
                break;
            }
#ifdef GGML_USE_HIP
            // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#else
            NO_DEVICE_CODE;
#endif // GGML_USE_HIP
        }
    }

    __syncthreads();

    // Acquire peer's host_other writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: read peer's T_wire vector, cast both sides through T_wire for
    // bit-equivalence, sum in T_dst precision, and write back to recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(host_other[tail + tid]));
        }
    }
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// Q8 wire (GGML_CUDA_AR_Q8_BLOCK=qb): each block of qb F32 values is sent as qb int8 + one F32 scale
// (amax / 127).  Layout of a wire buffer: int8 q[ne] at 0, float d[ne/qb] at align16(ne).
// One warp per block.
static __global__ void ggml_cuda_ar_q8_quantize_kernel(
        const float * __restrict__ x, int8_t * __restrict__ q, float * __restrict__ d, int nblocks, int qb) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (warp >= nblocks) {
        return;
    }
    const float * xb = x + (int64_t) warp * qb;
    float amax = 0.0f;
    for (int j = lane; j < qb; j += WARP_SIZE) {
        amax = fmaxf(amax, fabsf(xb[j]));
    }
    amax = warp_reduce_max<WARP_SIZE>(amax);
    const float dd = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int8_t * qblk = q + (int64_t) warp * qb;
    for (int j = lane; j < qb; j += WARP_SIZE) {
        qblk[j] = (int8_t) max(-127, min(127, __float2int_rn(xb[j] * id)));
    }
    if (lane == 0) {
        d[warp] = dd;
    }
}

// dst = dequant(own) + dequant(peer).  Both GPUs add the same two dequantized values (addition is
// commutative), so the two replicas stay bit-identical.
static __global__ void ggml_cuda_ar_q8_add_kernel(
        float * __restrict__ dst,
        const int8_t * __restrict__ qa, const float * __restrict__ da,
        const int8_t * __restrict__ qp, const float * __restrict__ dp,
        int count, int qb) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const int b = i / qb;
        dst[i] = (float) qa[i] * da[b] + (float) qp[i] * dp[b];
    }
}

// Q12 wire (GGML_CUDA_AR_Q_BITS=12): as the Q8 wire with 12-bit integers (amax / 2047), two values packed in three
// bytes: 1.5 bytes per value + one F32 scale per block, 16x finer than Q8.  Layout: uint8 q[ne*3/2] at 0, float
// d[ne/qb] at align16(ne*3/2).  One warp per block.
static __global__ void ggml_cuda_ar_q12_quantize_kernel(
        const float * __restrict__ x, uint8_t * __restrict__ q, float * __restrict__ d, int nblocks, int qb) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (warp >= nblocks) {
        return;
    }
    const float * xb = x + (int64_t) warp * qb;
    float amax = 0.0f;
    for (int j = lane; j < qb; j += WARP_SIZE) {
        amax = fmaxf(amax, fabsf(xb[j]));
    }
    amax = warp_reduce_max<WARP_SIZE>(amax);
    const float dd = amax / 2047.0f;
    const float id = amax > 0.0f ? 2047.0f / amax : 0.0f;
    uint8_t * qblk = q + (int64_t) warp * (qb / 2 * 3);
    for (int pq = lane; pq < qb / 2; pq += WARP_SIZE) {
        const int a = max(-2047, min(2047, __float2int_rn(xb[2 * pq]     * id))) & 0xfff;
        const int b = max(-2047, min(2047, __float2int_rn(xb[2 * pq + 1] * id))) & 0xfff;
        qblk[3 * pq]     = (uint8_t) (a & 0xff);
        qblk[3 * pq + 1] = (uint8_t) ((a >> 8) | ((b & 0xf) << 4));
        qblk[3 * pq + 2] = (uint8_t) (b >> 4);
    }
    if (lane == 0) {
        d[warp] = dd;
    }
}

static __device__ __forceinline__ float ggml_cuda_ar_q12_get(const uint8_t * __restrict__ q, const float * __restrict__ d, int i, int qb) {
    const int b  = i / qb;
    const int ib = i - b * qb;
    const uint8_t * t = q + (int64_t) b * (qb / 2 * 3) + 3 * (ib >> 1);
    int v = (ib & 1) ? ((t[1] >> 4) | (t[2] << 4)) : (t[0] | ((t[1] & 0xf) << 8));
    v = (v << 20) >> 20; // sign extension of the 12 bits
    return (float) v * d[b];
}

// dst = dequant(own) + dequant(peer): the same two terms on both GPUs
static __global__ void ggml_cuda_ar_q12_add_kernel(
        float * __restrict__ dst,
        const uint8_t * __restrict__ qa, const float * __restrict__ da,
        const uint8_t * __restrict__ qp, const float * __restrict__ dp,
        int count, int qb) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        dst[i] = ggml_cuda_ar_q12_get(qa, da, i, qb) + ggml_cuda_ar_q12_get(qp, dp, i, qb);
    }
}

static size_t ggml_cuda_ar_q8_scale_offset(int64_t ne) {
    return ((size_t) ne + 15) & ~(size_t) 15;
}

// With k outliers per block (GGML_CUDA_AR_Q8_OUTLIERS): the k largest |x| of each block travel as BF16 value +
// uint8 index, and the int8 scale is taken from the remaining values.  Layout after the scales:
// bf16 ov[nb*k] at align16, uint8 oi[nb*k] at align16.
struct ggml_cuda_ar_q8_layout {
    size_t d_off, ov_off, oi_off, total;
};

static ggml_cuda_ar_q8_layout ggml_cuda_ar_q8_get_layout(int64_t ne, int qb, int k, int bits = 8) {
    const size_t nb = (size_t) (ne / qb);
    ggml_cuda_ar_q8_layout l;
    if (bits == 12) {
        l.d_off  = ggml_cuda_ar_q8_scale_offset(ne / 2 * 3);
        l.ov_off = l.oi_off = l.total = l.d_off + nb * sizeof(float);
        return l;
    }
    l.d_off  = ggml_cuda_ar_q8_scale_offset(ne);
    l.ov_off = (l.d_off + nb * sizeof(float) + 15) & ~(size_t) 15;
    l.oi_off = (l.ov_off + nb * k * sizeof(nv_bfloat16) + 15) & ~(size_t) 15;
    l.total  = k > 0 ? l.oi_off + nb * k : l.d_off + nb * sizeof(float);
    return l;
}

static size_t ggml_cuda_ar_q8_wire_bytes(int64_t ne, int qb, int k = 0, int bits = 8) {
    return ggml_cuda_ar_q8_get_layout(ne, qb, k, bits).total;
}

// Q8 + k outliers, qb <= 256 (each lane holds qb/32 <= 8 values).  One warp per block.
static __global__ void ggml_cuda_ar_q8o_quantize_kernel(
        const float * __restrict__ x, int8_t * __restrict__ q, float * __restrict__ d,
        nv_bfloat16 * __restrict__ ov, uint8_t * __restrict__ oi, int nblocks, int qb, int k) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (warp >= nblocks) {
        return;
    }
    const int per = qb / WARP_SIZE;
    const float * xb = x + (int64_t) warp * qb;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = j < per ? xb[lane + WARP_SIZE * j] : 0.0f;
    }
    unsigned taken = 0;
    for (int o = 0; o < k; ++o) {
        float best = -1.0f;
        int   bi   = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a = fabsf(v[j]);
            if (j < per && !((taken >> j) & 1) && a > best) {
                best = a;
                bi   = lane + WARP_SIZE * j;
            }
        }
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffff, best, off);
            const int   ib = __shfl_xor_sync(0xffffffff, bi, off);
            if (ob > best || (ob == best && ib < bi)) {
                best = ob;
                bi   = ib;
            }
        }
        if ((bi % WARP_SIZE) == lane) {
            const int j = bi / WARP_SIZE;
            taken |= 1u << j;
            float val = 0.0f;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                if (jj == j) {
                    val = v[jj];
                }
            }
            ov[(int64_t) warp * k + o] = __float2bfloat16(val);
            oi[(int64_t) warp * k + o] = (uint8_t) bi;
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < per && !((taken >> j) & 1)) {
            amax = fmaxf(amax, fabsf(v[j]));
        }
    }
    amax = warp_reduce_max<WARP_SIZE>(amax);
    const float dd = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int8_t * qblk = q + (int64_t) warp * qb;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < per) {
            qblk[lane + WARP_SIZE * j] = ((taken >> j) & 1) ? (int8_t) 0 :
                (int8_t) max(-127, min(127, __float2int_rn(v[j] * id)));
        }
    }
    if (lane == 0) {
        d[warp] = dd;
    }
}

// dst = value(own) + value(peer), value = outlier BF16 if the position is an outlier of that side, else q*d.
// Same two terms on both GPUs, commutative add: replicas stay identical.
static __global__ void ggml_cuda_ar_q8o_add_kernel(
        float * __restrict__ dst,
        const int8_t * __restrict__ qa, const float * __restrict__ da, const nv_bfloat16 * __restrict__ ova, const uint8_t * __restrict__ oia,
        const int8_t * __restrict__ qp, const float * __restrict__ dp, const nv_bfloat16 * __restrict__ ovp, const uint8_t * __restrict__ oip,
        int count, int qb, int k) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const int b  = i / qb;
        const int ib = i - b * qb;
        float a = (float) qa[i] * da[b];
        float c = (float) qp[i] * dp[b];
        for (int o = 0; o < k; ++o) {
            if (oia[b * k + o] == ib) { a = __bfloat162float(ova[b * k + o]); }
            if (oip[b * k + o] == ib) { c = __bfloat162float(ovp[b * k + o]); }
        }
        dst[i] = a + c;
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Two slots is sufficient:
// lockstep guarantees the two GPUs are at most one AR (or chunk) apart, so
// slot[N%2] is always safe to reuse -- peer has already consumed slot[N%2]
// from AR N-2 by the time we get to AR N.  acquire_slot's
// cudaEventSynchronize on ev.ker for both devices makes that consumption
// explicit before we overwrite host_buf[slot] for the new AR.
// GGML_CUDA_AR_POOL (2..8, default 2): slots in use. The host waits for the AR that last used a slot before reusing
// it, so with 2 slots the host stayed about one AR ahead of the GPUs and every subgraph after an AR was launched on the
// critical path. More slots keep the same guarantee at a larger distance and let the host run ahead; measured neutral in
// decode (the host already waits for the GPUs there), so the default stays 2 (8 slots cost 6 MB more VRAM per device).
static constexpr int GGML_CUDA_AR_POOL_SIZE = 8;

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// AR wire size at which the copy-engine path takes over from the chunked-
// kernel path.  Override via GGML_CUDA_AR_COPY_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    uint64_t call_count;
    int      pool_n = 2;   // slots in use (GGML_CUDA_AR_POOL), <= GGML_CUDA_AR_POOL_SIZE
    uint64_t kernel_last = 0; // call_count right after the last chunked-kernel call (GGML_CUDA_AR_KERNEL_GPU_WAIT)

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;

    // Optional P2P mode (GGML_CUDA_AR_P2P, bit 0 = chunked kernel, bit 1 = copy-engine path).
    // Data only ever moves by peer WRITES (kernel stores or cudaMemcpyPeerAsync); every read is local,
    // so it also works on platforms that forward P2P writes but not P2P reads.
    bool   p2p_kernel;                          // chunked kernel stores into the peer's VRAM
    bool   p2p_copy;                            // copy-engine path: one peer copy instead of D2H + H2D
    char * p2p_rx[GGML_CUDA_MAX_DEVICES];       // per device: POOL_SIZE * buf_bytes, written by the peer
    char * p2p_arrival[GGML_CUDA_MAX_DEVICES];  // per device: arrival ints written by the peer, read locally

    // Hybrid copy path (GGML_CUDA_AR_P2P bit 2).  On this platform the two directions of a concurrent peer
    // exchange are not symmetric: posted writes flowing toward the chipset-attached GPU starve that GPU's own
    // upstream writes (measured 6.8 vs 2.6 GB/s, cuda_tests/bidir).  Upstream writes run at full rate when the
    // downstream traffic is read completions instead.  So the stage rank (the GPU whose outgoing direction is
    // the strong one) does D2H into pinned host memory and the other GPU pulls it with H2D (DMA reads), while
    // the other GPU still pushes its own contribution by a peer copy.
    bool         p2p_hybrid;
    int          stage_rank;                    // device index whose contribution goes through host memory
    cudaStream_t streams2[GGML_CUDA_MAX_DEVICES]; // second copy stream: H2D runs beside the peer copy

    // Split all-reduce (start / finish) for copy-compute overlap.  The caller splits the producing matmul
    // into token chunks and calls start(k), computes chunk k+1, then finish(k).  Two chunks can be in
    // flight, so every buffer has two halves indexed by parity q.  Only the BF16-wire copy path with
    // peer copy or hybrid copy is split; anything else runs synchronously inside start().
    size_t        ov_half;                                      // bytes per parity half (copy_bytes / 2)
    nv_bfloat16 * ov_bf16[GGML_CUDA_MAX_DEVICES][2];            // persistent BF16 wire buffers
    cudaEvent_t   ov_add_done[GGML_CUDA_MAX_DEVICES][2];        // add of parity q done with dev_tmp half q
    cudaEvent_t   ov_h2d_done[2];                               // hybrid: H2D of parity q done reading host half q
    bool          ov_add_valid[2];
    bool          ov_h2d_valid[2];
    int           ov_slot[2];                                   // event slot used by the start of parity q
    uint64_t      ov_count;
    bool          regular_since_overlap;                        // a regular copy AR ran after the last start()
    bool          ov_q8[2];                                     // parity q was sent in the Q8 wire format
    bool          ov_exact[2];                                  // parity q was sent as the F32 bytes of the tensor

    // Q8 wire (GGML_CUDA_AR_Q8_BLOCK, 0 = off): every split-eligible reduction (also the ones not split for
    // overlap) is sent as int8 blocks with one F32 scale instead of BF16.  Lossy; measured with KL.
    int           q8_block;
    int           q_bits = 8;                                   // 8 or 12 (GGML_CUDA_AR_Q_BITS), see the Q12 wire
    int           q8_outliers;                                  // GGML_CUDA_AR_Q8_OUTLIERS: per block, 0..4 (needs block <= 256)
};

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int slot;
    int token;
};

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p) {
    const int  slot        = static_cast<int>(p->call_count % p->pool_n);
    const bool pool_lapped = p->call_count >= (uint64_t) p->pool_n;
    p->call_count++;

    if (pool_lapped) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventSynchronize(p->ev_pool[i][slot].ker));
        }
    }

    return { slot, (int) p->call_count };
}

// chunked kernel path without the host wait (GGML_CUDA_AR_KERNEL_NO_WAIT=1): the kernel itself keeps the two devices in
// lockstep. A device starts AR N+2 (same slot parity as N) only after its AR N+1 saw the peer's N+1 signal, which the peer
// writes after its AR N read the slot, so neither the wire buffer nor the arrival token of the slot is overwritten while
// still in use. The host then runs ahead of the GPUs instead of waiting ~one AR behind them (decode: two event
// synchronizes per AR on the host critical path).
static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot_kernel(ggml_cuda_ar_pipeline * p) {
    static const bool no_wait = ggml_cuda_ar_env_u64("GGML_CUDA_AR_KERNEL_NO_WAIT", 0) != 0;
    if (!no_wait) {
        return ggml_cuda_ar_acquire_slot(p);
    }
    const int slot = static_cast<int>(p->call_count % p->pool_n);
    p->call_count++;
    return { slot, (int) p->call_count };
}

// start()/finish() path: no host wait.  Its buffers (ov_bf16 / dev_tmp / host_large halves of parity q) are
// protected by stream waits: the compute stream waits for the outgoing copies in finish() before the next write of
// the same parity, and the copy streams wait for ov_add_done / ov_h2d_done of that parity.  The events of a slot
// are only re-recorded after every wait that used them was enqueued (stream waits bind to the record at enqueue
// time).  Blocking here kept the host at most ~one AR ahead of the GPUs, so every subgraph after an AR started
// late by its own launch time (nsys: ~0.55 ms of idle GPU per AR in prefill).
// GGML_CUDA_AR_START_SYNC=1 restores the blocking acquire.
static int ggml_cuda_ar_acquire_slot_start(ggml_cuda_ar_pipeline * p) {
    static const bool sync = ggml_cuda_ar_env_u64("GGML_CUDA_AR_START_SYNC", 0) != 0;
    if (sync) {
        return ggml_cuda_ar_acquire_slot(p).slot;
    }
    const int slot = static_cast<int>(p->call_count % p->pool_n);
    p->call_count++;
    return slot;
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices != 2) {
        GGML_LOG_DEBUG("%s: internal AllReduce only supports n_devices=2 (got %zu); "
                       "falling back\n", __func__, n_devices);
        return nullptr;
    }

    // The chunked kernel uses __nanosleep (NVIDIA, sm70+) or
    // __builtin_amdgcn_s_sleep (AMD).
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_VOLTA) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_VOLTA, devices[i], cc);
            return nullptr;
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->pool_n           = (int) std::min<uint64_t>(GGML_CUDA_AR_POOL_SIZE, std::max<uint64_t>(2, ggml_cuda_ar_env_u64("GGML_CUDA_AR_POOL", 2)));
    // With the P2P copy / hybrid paths the start/finish wire buffers (ov_bf16, 2 x copy_bytes/2 per device)
    // come on top of dev_tmp.  Default to 16 MB there so dev_tmp + ov_bf16 = 32 MB, the same VRAM as the
    // stock 32 MB dev_tmp: at full context the tensor split has only ~40 MB of headroom.  16 MB covers an
    // F32 reduction of 819 tokens x 5120 and a Q8 wire of ~1600 tokens; larger ones take the other paths.
    // GGML_CUDA_AR_COPY_MAX_BYTES overrides (1 MB .. 32 MB).
    {
        const uint64_t p2p_mode = ggml_cuda_ar_env_u64("GGML_CUDA_AR_P2P", 0);
        const size_t   def      = (p2p_mode & 6) ? GGML_CUDA_AR_COPY_MAX_BYTES / 2 : GGML_CUDA_AR_COPY_MAX_BYTES;
        size_t         cb       = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_MAX_BYTES", def);
        cb = std::min(std::max(cb, (size_t) 1024 * 1024), GGML_CUDA_AR_COPY_MAX_BYTES);
        p->copy_bytes = (cb / 256) * 256;
    }
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Default 1: BF16 round-trip is always on for F32 inputs (any non-zero
    // ne).  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable, or to a larger
    // byte threshold to opt out for small tensors.
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 1);
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t)p->pool_n * n_devices *
        GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
    // kernel can write the next slot's data while the peer is still reading
    // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_buf_total = (size_t) p->pool_n * p->buf_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                           __func__, host_buf_total);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Copy-engine path: pinned host staging + device scratch, sized for the
    // largest tensor we accept on this path (GGML_CUDA_AR_COPY_MAX_BYTES).
    // dev_tmp is single-buffered; cross-AR safety is enforced by an explicit
    // cross-stream wait in copy_impl on the prior AR's add_kernel-done event.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                           __func__, p->copy_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, p->copy_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        ggml_cuda_addr_trace("all-reduce copy scratch", p->devices[i], p->dev_tmp[i], p->copy_bytes);
    }

    // Optional P2P mode.  Needs peer access both ways; falls back to host staging otherwise.
    {
        const uint64_t mode = ggml_cuda_ar_env_u64("GGML_CUDA_AR_P2P", 0);
        bool can = mode != 0 && n_devices == 2;
        for (size_t i = 0; can && i < n_devices; ++i) {
            int ok = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&ok, p->devices[i], p->devices[1 - i]));
            can = ok != 0;
        }
        if (mode != 0 && !can) {
            GGML_LOG_WARN("%s: GGML_CUDA_AR_P2P=%llu ignored: no peer access between the two GPUs\n",
                          __func__, (unsigned long long) mode);
        }
        if (can) {
            const size_t arrival_bytes_dev =
                (size_t) p->pool_n * n_devices * GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
            for (size_t i = 0; i < n_devices; ++i) {
                ggml_cuda_set_device(p->devices[i]);
                const cudaError_t rc = cudaDeviceEnablePeerAccess(p->devices[1 - i], 0);
                if (rc != cudaSuccess && rc != cudaErrorPeerAccessAlreadyEnabled) {
                    CUDA_CHECK(rc);
                }
                (void) cudaGetLastError();
                CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&p->p2p_rx[i]), (size_t) p->pool_n * p->buf_bytes));
                CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&p->p2p_arrival[i]), arrival_bytes_dev));
                ggml_cuda_addr_trace("all-reduce receive pool", p->devices[i], p->p2p_rx[i], (size_t) p->pool_n * p->buf_bytes);
                ggml_cuda_addr_trace("all-reduce arrival flags", p->devices[i], p->p2p_arrival[i], arrival_bytes_dev);
                CUDA_CHECK(cudaMemset(p->p2p_arrival[i], 0, arrival_bytes_dev));
            }
            p->p2p_kernel = (mode & 1) != 0;
            p->p2p_copy   = (mode & 2) != 0;
            p->p2p_hybrid = (mode & 4) != 0;
            p->stage_rank = (int) ggml_cuda_ar_env_u64("GGML_CUDA_AR_STAGE_RANK", 0) != 0 ? 1 : 0;
            if (p->p2p_hybrid) {
                p->p2p_copy = false;
                for (size_t i = 0; i < n_devices; ++i) {
                    ggml_cuda_set_device(p->devices[i]);
                    CUDA_CHECK(cudaStreamCreateWithFlags(&p->streams2[i], cudaStreamNonBlocking));
                }
                GGML_LOG_INFO("%s: AllReduce copy-engine path: hybrid (rank %d via host D2H + peer H2D, rank %d by peer copy)\n",
                              __func__, p->stage_rank, 1 - p->stage_rank);
            }
            if (p->p2p_copy || p->p2p_hybrid) {
                const int qb = (int) ggml_cuda_ar_env_u64("GGML_CUDA_AR_Q8_BLOCK", 0);
                p->q8_block = (qb >= 32 && qb <= 4096 && qb % 32 == 0) ? qb : 0;
                if (qb != 0 && p->q8_block == 0) {
                    GGML_LOG_WARN("%s: GGML_CUDA_AR_Q8_BLOCK=%d ignored (multiple of 32 in 32..4096)\n", __func__, qb);
                }
                const int ko = (int) ggml_cuda_ar_env_u64("GGML_CUDA_AR_Q8_OUTLIERS", 0);
                p->q8_outliers = (p->q8_block && p->q8_block <= 256 && ko >= 0 && ko <= 4) ? ko : 0;
                if (ko != p->q8_outliers) {
                    GGML_LOG_WARN("%s: GGML_CUDA_AR_Q8_OUTLIERS=%d ignored (0..4, needs Q8 block <= 256)\n", __func__, ko);
                }
                p->q_bits = ggml_cuda_ar_env_u64("GGML_CUDA_AR_Q_BITS", 8) == 12 ? 12 : 8;
                if (p->q_bits == 12) {
                    p->q8_outliers = 0;
                }
                if (p->q8_block) {
                    GGML_LOG_WARN("%s: AllReduce Q%d wire: blocks of %d + F32 scale, %d BF16 outliers per block\n", __func__, p->q_bits, p->q8_block, p->q8_outliers);
                    GGML_LOG_INFO("%s: AllReduce Q8 wire: blocks of %d int8 + F32 scale, %d BF16 outliers per block\n",
                                  __func__, p->q8_block, p->q8_outliers);
                }
                p->ov_half = p->copy_bytes / 2;
                for (size_t i = 0; i < n_devices; ++i) {
                    ggml_cuda_set_device(p->devices[i]);
                    for (int q = 0; q < 2; ++q) {
                        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&p->ov_bf16[i][q]), p->ov_half));
                        ggml_cuda_addr_trace("all-reduce bf16 half", p->devices[i], p->ov_bf16[i][q], p->ov_half);
                        CUDA_CHECK(cudaEventCreateWithFlags(&p->ov_add_done[i][q], cudaEventDisableTiming));
                    }
                }
                ggml_cuda_set_device(p->devices[1 - p->stage_rank]);
                for (int q = 0; q < 2; ++q) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&p->ov_h2d_done[q], cudaEventDisableTiming));
                }
            }
            GGML_LOG_INFO("%s: AllReduce P2P mode: chunked kernel %s, copy-engine path %s\n", __func__,
                          p->p2p_kernel ? "peer writes" : "host staging", p->p2p_copy ? "peer copy" : "host staging");
        }
    }

    GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, "
                  "%zu KB chunked kernel staging + %zu MB copy-engine staging per GPU\n",
                  __func__, n_devices, p->buf_bytes >> 10, p->copy_bytes >> 20);

    return p;
}

// P2P mode: arrival int for (slot, rank) stored in the VRAM of device index `owner`.
static int * ggml_cuda_ar_p2p_arrival_ptr(const ggml_cuda_ar_pipeline * p, int owner, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->p2p_arrival[owner] + offset);
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->host_large[i].free();
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
    }
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->p2p_rx[i])      { CUDA_CHECK(cudaFree(p->p2p_rx[i])); }
        if (p->p2p_arrival[i]) { CUDA_CHECK(cudaFree(p->p2p_arrival[i])); }
        if (p->streams2[i])    { CUDA_CHECK(cudaStreamSynchronize(p->streams2[i])); CUDA_CHECK(cudaStreamDestroy(p->streams2[i])); }
        for (int q = 0; q < 2; ++q) {
            if (p->ov_bf16[i][q])     { CUDA_CHECK(cudaFree(p->ov_bf16[i][q])); }
            if (p->ov_add_done[i][q]) { CUDA_CHECK(cudaEventDestroy(p->ov_add_done[i][q])); }
        }
    }
    for (int q = 0; q < 2; ++q) {
        if (p->ov_h2d_done[q]) { CUDA_CHECK(cudaEventDestroy(p->ov_h2d_done[q])); }
    }
    p->arrival.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.  Also
        // record AR-done as ev.ker for acquire_slot's pool-wraparound sync.
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// P2P copy-engine path: each GPU pushes its contribution straight into the peer's dev_tmp with one
// cudaMemcpyPeerAsync (copy engine, peer writes only), then adds dev_tmp locally on its compute stream.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_p2p_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: push my contribution into the peer's dev_tmp.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);
        // The peer's previous add_kernel must be done reading dev_tmp[peer] before we overwrite it.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[peer]));
        }
        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }
        CUDA_CHECK(cudaMemcpyPeerAsync(p->dev_tmp[peer], p->devices[peer], src_buf[i], p->devices[i], nbytes, p->streams[i]));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[0], p->streams[i]));
    }

    // Stage 2: add the peer's contribution once it arrived and my own push no longer reads src_buf[i].
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[peer][slot].cpy[0]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].cpy[0]));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i], reinterpret_cast<const T_src *>(p->dev_tmp[i]), (int) ne);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }
    p->dev_tmp_kernel_done_valid = true;
    return true;
}

// Hybrid copy path (see p2p_hybrid).  s = stage rank, r = the other GPU.
//   s: D2H src_buf[s] -> host_large[s] in chunks (streams[s]), events cpy[c] on ev_pool[s]
//   r: peer copy src_buf[r] -> dev_tmp[s]       (streams[r]),  event cpy[0] on ev_pool[r]
//   r: H2D host_large[s] chunk c -> dev_tmp[r]  (streams2[r]), after cpy[c] of s; event h2d on ev_pool[r]
// Then each GPU adds dev_tmp locally on its compute stream.  All reads of peer data are local or host reads.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_hybrid_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const int s = p->stage_rank;
    const int r = 1 - s;
    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    ggml_backend_cuda_context * cuda_ctx[2] = {};
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);
        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);   // streams[i] waits for the producer
        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }
    }

    // s: D2H into host_large[s].  r's previous H2D must be done reading host_large[s].
    ggml_cuda_set_device(p->devices[s]);
    if (p->host_large_read_done_valid) {
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[s], p->host_large_read_done[r]));
    }
    for (size_t c = 0; c < copy_chunks; ++c) {
        const size_t off = c * chunk_bytes;
        const size_t len = std::min(chunk_bytes, nbytes - off);
        CUDA_CHECK(cudaMemcpyAsync(p->host_large[s].host + off, reinterpret_cast<char *>(src_buf[s]) + off, len,
                                   cudaMemcpyDeviceToHost, p->streams[s]));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[s][slot].cpy[c], p->streams[s]));
    }

    // r: peer copy into dev_tmp[s] (s's previous add must be done with dev_tmp[s]).
    ggml_cuda_set_device(p->devices[r]);
    if (p->dev_tmp_kernel_done_valid) {
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[r], p->dev_tmp_kernel_done[s]));
    }
    CUDA_CHECK(cudaMemcpyPeerAsync(p->dev_tmp[s], p->devices[s], src_buf[r], p->devices[r], nbytes, p->streams[r]));
    CUDA_CHECK(cudaEventRecord(p->ev_pool[r][slot].cpy[0], p->streams[r]));

    // r: H2D of s's chunks into dev_tmp[r] on the second stream (r's previous add must be done with dev_tmp[r]).
    CUDA_CHECK(cudaStreamWaitEvent(p->streams2[r], p->ev_pool[r][slot].app));
    if (p->dev_tmp_kernel_done_valid) {
        CUDA_CHECK(cudaStreamWaitEvent(p->streams2[r], p->dev_tmp_kernel_done[r]));
    }
    for (size_t c = 0; c < copy_chunks; ++c) {
        const size_t off = c * chunk_bytes;
        const size_t len = std::min(chunk_bytes, nbytes - off);
        CUDA_CHECK(cudaStreamWaitEvent(p->streams2[r], p->ev_pool[s][slot].cpy[c]));
        CUDA_CHECK(cudaMemcpyAsync(p->dev_tmp[r] + off, p->host_large[s].host + off, len,
                                   cudaMemcpyHostToDevice, p->streams2[r]));
    }
    CUDA_CHECK(cudaEventRecord(p->host_large_read_done[r], p->streams2[r]));
    CUDA_CHECK(cudaEventRecord(p->ev_pool[r][slot].h2d, p->streams2[r]));

    // Adds.  s: peer data arrived (r's cpy[0]) and own D2H no longer reads src_buf[s] (last cpy chunk).
    //        r: H2D done and own peer copy no longer reads src_buf[r].
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cudaStream_t cs = cuda_ctx[i]->stream();
        if (i == s) {
            CUDA_CHECK(cudaStreamWaitEvent(cs, p->ev_pool[r][slot].cpy[0]));
            CUDA_CHECK(cudaStreamWaitEvent(cs, p->ev_pool[s][slot].cpy[copy_chunks - 1]));
        } else {
            CUDA_CHECK(cudaStreamWaitEvent(cs, p->ev_pool[r][slot].h2d));
            CUDA_CHECK(cudaStreamWaitEvent(cs, p->ev_pool[r][slot].cpy[0]));
        }
        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cs>>>(
            dst_buf[i], reinterpret_cast<const T_src *>(p->dev_tmp[i]), (int) ne);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cs));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cs));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid  = true;
    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    p->regular_since_overlap = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = p->p2p_hybrid ?
            ggml_cuda_ar_allreduce_copy_hybrid_impl<T_src, T_dst>(p, backends, src, dst, compute, outer_ne, outer_nbytes) :
            p->p2p_copy ?
            ggml_cuda_ar_allreduce_copy_p2p_impl<T_src, T_dst>(p, backends, src, dst, compute, outer_ne, outer_nbytes) :
            ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Split all-reduce for copy-compute overlap (see ov_* fields).
// ---------------------------------------------------------------------------

// Can this reduction go through start/finish?  The same predicate guards the Q8 detour in
// ggml_cuda_ar_allreduce(), so start() never recurses.
// the logits (llama names them result_output) are reduced in F32: a lossy wire (BF16, Q8) flips near ties of the top token
static bool ggml_cuda_ar_exact(ggml_tensor ** tensors) {
    static const bool on = ggml_cuda_ar_env_u64("GGML_CUDA_AR_EXACT_LOGITS", 1) != 0;
    // the candidates of the split top-k (ggml_internal_topk_pack) carry scores and column ids: always exact
    if (strstr(tensors[0]->name, "topk_cand") != nullptr) {
        return true;
    }
    return on && strncmp(tensors[0]->name, "result_output", 13) == 0;
}

// Q8 wire for this reduction: GGML_CUDA_AR_Q8_BLOCK > 0 and, with GGML_CUDA_AR_Q8_NAME=a,b,..., only for tensors whose
// name contains one of the substrings (e.g. the MoE outputs), the others keep the BF16 wire. GGML_CUDA_AR_NAMES=1 logs
// a histogram of the reduced tensor names (debug).
static bool ggml_cuda_ar_q8_for(const ggml_cuda_ar_pipeline * p, ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    if (p->q8_block <= 0 || ne % p->q8_block != 0) {
        return false;
    }
    static const std::vector<std::string> pats = [] {
        std::vector<std::string> v;
        const char * e = getenv("GGML_CUDA_AR_Q8_NAME");
        if (e) {
            std::string str(e);
            size_t a = 0;
            while (a <= str.size()) {
                size_t b = str.find(',', a);
                if (b == std::string::npos) b = str.size();
                if (b > a) v.push_back(str.substr(a, b - a));
                a = b + 1;
            }
        }
        return v;
    }();
    if (pats.empty()) {
        return true;
    }
    for (const auto & pat : pats) {
        if (strstr(tensors[0]->name, pat.c_str()) != nullptr) {
            return true;
        }
    }
    return false;
}

static void ggml_cuda_ar_names_trace(ggml_tensor ** tensors) {
    static const bool on = ggml_cuda_ar_env_u64("GGML_CUDA_AR_NAMES", 0) != 0;
    if (!on) {
        return;
    }
    static std::map<std::string, long> h;
    static long n = 0;
    std::string k = tensors[0]->name;
    const size_t dash = k.rfind('-');
    if (dash != std::string::npos) k = k.substr(0, dash);
    h[k]++;
    if (++n % 5000 == 0) {
        std::string out;
        for (auto & kv : h) out += kv.first + "=" + std::to_string(kv.second) + " ";
        GGML_LOG_WARN("AR_NAMES %s\n", out.c_str());
    }
}

// the candidates of the split top-k go through start/finish in F32: the same copies with the tensor bytes as the wire
// (a device-to-device copy in place of the BF16 conversion, the F32 add kernel in finish). The logits keep the
// synchronous path. GGML_CUDA_AR_EXACT_OVERLAP=0 sends the candidates through the synchronous path too.
static bool ggml_cuda_ar_exact_overlap(const ggml_cuda_ar_pipeline * p, ggml_tensor ** tensors) {
    static const bool on = ggml_cuda_ar_env_u64("GGML_CUDA_AR_EXACT_OVERLAP", 1) != 0;
    if (!on || strstr(tensors[0]->name, "topk_cand") == nullptr) {
        return false;
    }
    const int64_t ne   = ggml_nelements(tensors[0]);
    const size_t  wire = (size_t) ne * sizeof(float);
    bool ok = (p->p2p_copy || p->p2p_hybrid) && p->ov_bf16[0][0] != nullptr && tensors[0]->type == GGML_TYPE_F32 &&
              p->copy_threshold > 0 && wire >= p->copy_threshold && wire <= p->ov_half &&
              ne <= std::numeric_limits<int>::max();
    for (int i = 0; ok && i < p->n_devices; ++i) {
        ok = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && ggml_nelements(tensors[i]) == ne;
    }
    return ok;
}

static bool ggml_cuda_ar_split_ok(const ggml_cuda_ar_pipeline * p, ggml_tensor ** tensors) {
    if (ggml_cuda_ar_exact(tensors)) {
        return ggml_cuda_ar_exact_overlap(p, tensors);
    }
    const int64_t ne     = ggml_nelements(tensors[0]);
    const size_t  nbytes = (size_t) ne * sizeof(nv_bfloat16);
    const bool    q8     = ggml_cuda_ar_q8_for(p, tensors);
    const size_t  wire   = q8 ? ggml_cuda_ar_q8_wire_bytes(ne, p->q8_block, p->q8_outliers, p->q_bits) : nbytes;
    bool ok = (p->p2p_copy || p->p2p_hybrid) && p->ov_bf16[0][0] != nullptr &&
              tensors[0]->type == GGML_TYPE_F32 && p->bf16_threshold > 0 &&
              (size_t) ne * sizeof(float) >= p->bf16_threshold &&
              p->copy_threshold > 0 && nbytes >= p->copy_threshold && wire <= p->ov_half &&
              ne <= std::numeric_limits<int>::max();
    for (int i = 0; ok && i < p->n_devices; ++i) {
        ok = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && ggml_nelements(tensors[i]) == ne;
    }
    return ok;
}

int ggml_cuda_ar_allreduce_start(ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, ggml_tensor ** tensors) {
    if (!ggml_cuda_ar_split_ok(p, tensors)) {
        return ggml_cuda_ar_allreduce(p, backends, tensors) ? -1 : -2;
    }
    const int64_t ne     = ggml_nelements(tensors[0]);
    const bool    exact  = ggml_cuda_ar_exact(tensors); // split_ok: an exact tensor that takes this path, wire = its bytes
    const bool    q8     = !exact && ggml_cuda_ar_q8_for(p, tensors);
    const size_t  nbytes = exact ? (size_t) ne * sizeof(float) :
        q8 ? ggml_cuda_ar_q8_wire_bytes(ne, p->q8_block, p->q8_outliers, p->q_bits) : (size_t) ne * sizeof(nv_bfloat16);

    const int    q    = (int) (p->ov_count++ & 1);
    const size_t off  = (size_t) q * p->ov_half;
    const int    slot = ggml_cuda_ar_acquire_slot_start(p);
    p->ov_slot[q]  = slot;
    p->ov_q8[q]    = q8;
    p->ov_exact[q] = exact;
    const bool after_regular = p->regular_since_overlap;

    ggml_backend_cuda_context * cuda_ctx[2] = {};
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);
        if (q8) {
            const int nblocks = (int) (ne / p->q8_block);
            const int warps_per_cta = 8;
            char   * w  = reinterpret_cast<char *>(p->ov_bf16[i][q]);
            const ggml_cuda_ar_q8_layout lay = ggml_cuda_ar_q8_get_layout(ne, p->q8_block, p->q8_outliers, p->q_bits);
            int8_t * wq = reinterpret_cast<int8_t *>(w);
            float  * wd = reinterpret_cast<float *>(w + lay.d_off);
            const int grid = (nblocks + warps_per_cta - 1) / warps_per_cta;
            if (p->q_bits == 12) {
                ggml_cuda_ar_q12_quantize_kernel<<<grid, warps_per_cta * WARP_SIZE, 0, cuda_ctx[i]->stream()>>>(
                    static_cast<const float *>(tensors[i]->data), reinterpret_cast<uint8_t *>(w), wd, nblocks, p->q8_block);
            } else if (p->q8_outliers > 0) {
                ggml_cuda_ar_q8o_quantize_kernel<<<grid, warps_per_cta * WARP_SIZE, 0, cuda_ctx[i]->stream()>>>(
                    static_cast<const float *>(tensors[i]->data), wq, wd,
                    reinterpret_cast<nv_bfloat16 *>(w + lay.ov_off), reinterpret_cast<uint8_t *>(w + lay.oi_off),
                    nblocks, p->q8_block, p->q8_outliers);
            } else {
                ggml_cuda_ar_q8_quantize_kernel<<<grid, warps_per_cta * WARP_SIZE, 0, cuda_ctx[i]->stream()>>>(
                    static_cast<const float *>(tensors[i]->data), wq, wd, nblocks, p->q8_block);
            }
        } else if (exact) {
            CUDA_CHECK(cudaMemcpyAsync(p->ov_bf16[i][q], tensors[i]->data, nbytes, cudaMemcpyDeviceToDevice, cuda_ctx[i]->stream()));
        } else {
            to_bf16(tensors[i]->data, p->ov_bf16[i][q], ne, cuda_ctx[i]->stream());
        }
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);  // copy streams wait for the conversion
    }

    // Before writing into dev_tmp[x] half q: the add that last read it (same parity, or a regular AR) is done.
    auto wait_dev_tmp_free = [&](cudaStream_t st, int x) {
        if (after_regular && p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(st, p->dev_tmp_kernel_done[x]));
        }
        if (p->ov_add_valid[q]) {
            CUDA_CHECK(cudaStreamWaitEvent(st, p->ov_add_done[x][q]));
        }
    };

    if (p->p2p_hybrid) {
        const int s = p->stage_rank;
        const int r = 1 - s;
        // s: D2H into host half q, after the H2D that last read it.
        ggml_cuda_set_device(p->devices[s]);
        if (after_regular && p->host_large_read_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[s], p->host_large_read_done[r]));
        }
        if (p->ov_h2d_valid[q]) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[s], p->ov_h2d_done[q]));
        }
        CUDA_CHECK(cudaMemcpyAsync(p->host_large[s].host + off, p->ov_bf16[s][q], nbytes, cudaMemcpyDeviceToHost, p->streams[s]));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[s][slot].cpy[0], p->streams[s]));
        // r: peer copy into dev_tmp[s] half q.
        ggml_cuda_set_device(p->devices[r]);
        wait_dev_tmp_free(p->streams[r], s);
        CUDA_CHECK(cudaMemcpyPeerAsync(p->dev_tmp[s] + off, p->devices[s], p->ov_bf16[r][q], p->devices[r], nbytes, p->streams[r]));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[r][slot].cpy[0], p->streams[r]));
        // r: H2D host half q into dev_tmp[r] half q, on the second stream.
        CUDA_CHECK(cudaStreamWaitEvent(p->streams2[r], p->ev_pool[r][slot].app));
        wait_dev_tmp_free(p->streams2[r], r);
        CUDA_CHECK(cudaStreamWaitEvent(p->streams2[r], p->ev_pool[s][slot].cpy[0]));
        CUDA_CHECK(cudaMemcpyAsync(p->dev_tmp[r] + off, p->host_large[s].host + off, nbytes, cudaMemcpyHostToDevice, p->streams2[r]));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[r][slot].h2d, p->streams2[r]));
        CUDA_CHECK(cudaEventRecord(p->ov_h2d_done[q], p->streams2[r]));
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[r], p->streams2[r]));
        p->ov_h2d_valid[q]            = true;
        p->host_large_read_done_valid = true;
    } else {
        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            wait_dev_tmp_free(p->streams[i], peer);
            CUDA_CHECK(cudaMemcpyPeerAsync(p->dev_tmp[peer] + off, p->devices[peer], p->ov_bf16[i][q], p->devices[i], nbytes, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[0], p->streams[i]));
        }
    }
    p->regular_since_overlap = false;
    return q;
}

void ggml_cuda_ar_allreduce_finish(ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, ggml_tensor ** tensors, int q) {
    if (q < 0) {
        return;  // start() ran the reduction synchronously
    }
    const int64_t ne   = ggml_nelements(tensors[0]);
    const size_t  off  = (size_t) q * p->ov_half;
    const int     slot = p->ov_slot[q];
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        cudaStream_t cs = cuda_ctx->stream();
        if (p->p2p_hybrid) {
            const int r = 1 - p->stage_rank;
            if (i == r) {
                CUDA_CHECK(cudaStreamWaitEvent(cs, p->ev_pool[r][slot].h2d));
            } else {
                CUDA_CHECK(cudaStreamWaitEvent(cs, p->ev_pool[r][slot].cpy[0]));
            }
        } else {
            CUDA_CHECK(cudaStreamWaitEvent(cs, p->ev_pool[peer][slot].cpy[0]));
        }
        CUDA_CHECK(cudaStreamWaitEvent(cs, p->ev_pool[i][slot].cpy[0]));  // my outgoing copy no longer reads ov_bf16[i][q]

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        if (p->ov_q8[q]) {
            const ggml_cuda_ar_q8_layout lay = ggml_cuda_ar_q8_get_layout(ne, p->q8_block, p->q8_outliers, p->q_bits);
            const size_t   so = lay.d_off;
            const char   * own  = reinterpret_cast<const char *>(p->ov_bf16[i][q]);
            const char   * peer = p->dev_tmp[i] + off;
            if (p->q_bits == 12) {
                ggml_cuda_ar_q12_add_kernel<<<n_blocks, block_size, 0, cs>>>(
                    static_cast<float *>(tensors[i]->data),
                    reinterpret_cast<const uint8_t *>(own),  reinterpret_cast<const float *>(own + so),
                    reinterpret_cast<const uint8_t *>(peer), reinterpret_cast<const float *>(peer + so),
                    (int) ne, p->q8_block);
            } else if (p->q8_outliers > 0) {
                ggml_cuda_ar_q8o_add_kernel<<<n_blocks, block_size, 0, cs>>>(
                    static_cast<float *>(tensors[i]->data),
                    reinterpret_cast<const int8_t *>(own), reinterpret_cast<const float *>(own + so),
                    reinterpret_cast<const nv_bfloat16 *>(own + lay.ov_off), reinterpret_cast<const uint8_t *>(own + lay.oi_off),
                    reinterpret_cast<const int8_t *>(peer), reinterpret_cast<const float *>(peer + so),
                    reinterpret_cast<const nv_bfloat16 *>(peer + lay.ov_off), reinterpret_cast<const uint8_t *>(peer + lay.oi_off),
                    (int) ne, p->q8_block, p->q8_outliers);
            } else {
                ggml_cuda_ar_q8_add_kernel<<<n_blocks, block_size, 0, cs>>>(
                    static_cast<float *>(tensors[i]->data),
                    reinterpret_cast<const int8_t *>(own),  reinterpret_cast<const float *>(own + so),
                    reinterpret_cast<const int8_t *>(peer), reinterpret_cast<const float *>(peer + so),
                    (int) ne, p->q8_block);
            }
        } else if (p->ov_exact[q]) {
            ggml_cuda_ar_add_kernel<float, float><<<n_blocks, block_size, 0, cs>>>(
                static_cast<float *>(tensors[i]->data), reinterpret_cast<const float *>(p->dev_tmp[i] + off), (int) ne);
        } else {
            ggml_cuda_ar_add_kernel<float, nv_bfloat16><<<n_blocks, block_size, 0, cs>>>(
                static_cast<float *>(tensors[i]->data), reinterpret_cast<const nv_bfloat16 *>(p->dev_tmp[i] + off), (int) ne);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(p->ov_add_done[i][q], cs));
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cs));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cs));
    }
    p->ov_add_valid[q]           = true;
    p->dev_tmp_kernel_done_valid = true;
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    ggml_cuda_ar_names_trace(tensors);
    // Q8 wire: send every eligible reduction through start/finish (which own the Q8 buffers).
    // GGML_CUDA_AR_BF16_ASYNC=1: the exact BF16 wire takes the same path. The regular copy path below blocks the host in
    // acquire_slot (cudaEventSynchronize on the reduction two calls back), which paces the host to the GPUs and keeps
    // the lanes from overlapping the transfer of one ubatch with the compute of the other; start/finish only chain
    // stream events. Same arithmetic as the copy path (own and peer rounded to BF16, F32 sum).
    static const bool bf16_async = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_ASYNC", 0) != 0;
    if ((bf16_async || ggml_cuda_ar_q8_for(p, tensors)) && ggml_cuda_ar_split_ok(p, tensors)) {
        const int h = ggml_cuda_ar_allreduce_start(p, backends, tensors);
        ggml_cuda_ar_allreduce_finish(p, backends, tensors, h);
        return h != -2;
    }

    const size_t   input_nbytes = ggml_nbytes(tensors[0]);

    // BF16 round-trip: F32 inputs >= bf16_threshold are converted to BF16 for
    // the reduction (chunked or copy-engine), halving on-wire bytes. Matches
    // NCCL's behaviour. The pre-conversion zeroes inactive shards so the
    // inner paths see them as already-prepared compute tensors.
    const bool use_bf16 =
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold &&
        !ggml_cuda_ar_exact(tensors);

    const ggml_type kernel_type = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // Decide between copy-engine and chunked kernel paths based on the working
    // type's actual byte count.  No upper bound: copy_outer slices reductions
    // larger than copy_bytes into copy_bytes-sized pieces.
    const bool use_copy_engine =
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold;

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the copy_engine + use_bf16
    // path; the chunked kernel path's combined kernel does the conversion
    // inline as it writes to host_buf.
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && use_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            bf16_tmp[i].pool = &cuda_ctx->pool();
            bf16_tmp[i].alloc(ne);
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data, bf16_tmp[i].get(), ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(bf16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = bf16_tmp[i].get();
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = tensors[i]->data); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, backends, src, dst, inner_compute, ne);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        const size_t max_chunk_elems = p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.  Only ev.ker is
        // still recorded at end-of-AR for acquire_slot's pool-wraparound check.
        // GGML_CUDA_AR_KERNEL_GPU_WAIT=1 (default 0): the reuse of a slot waits on the devices instead of on the host.
        // The host wait (acquire_slot: cudaEventSynchronize on the reduction that last used the slot, two calls back on
        // this pipeline) is a pure host-side guard for the slot's wire buffer and arrival ints. With lanes, a decode
        // ubatch on lane 0 behind a prompt ubatch of another lane waits on the GPU for that prompt subgraph by subgraph
        // (meta lane events on the KV tensors), so the host wait turned that device ordering into a host stall: the
        // host could not queue the next prompt ubatch before the previous one was nearly done (prompt and decode in
        // series). Here every device's stream waits for the completion events of the slot's previous user on BOTH
        // devices before the kernel runs, the same guarantee on the GPU; all waits of both devices are queued before
        // any record of this call (a stream wait binds to the record current at enqueue time). Same kernel, same data:
        // the values do not change.
        // When the previous call on this pipeline (N-1) was also a chunked-kernel call, the waits are implied and skipped:
        // N runs on each device after N-1 completed there (same compute stream), N-1 completed only after it saw the
        // peer's N-1 token, and the peer wrote that token after its N-2 (the slot's previous user) completed. The
        // cross-device waits cost ~2.5 % of single-request decode (977K: 262 -> 256 tok/s) and decode is all kernel
        // calls, so they are only queued after a call of another path (copy / start-finish), which has no such handshake.
        static const bool gpu_wait = ggml_cuda_ar_env_u64("GGML_CUDA_AR_KERNEL_GPU_WAIT", 0) != 0;
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;

            ggml_cuda_ar_slot_info si;
            if (gpu_wait) {
                si.slot  = static_cast<int>(p->call_count % p->pool_n);
                const bool lapped    = p->call_count >= (uint64_t) p->pool_n;
                const bool prev_kern = p->kernel_last != 0 && p->kernel_last == p->call_count;
                p->call_count++;
                p->kernel_last = p->call_count;
                si.token = (int) p->call_count;
                if (lapped && !prev_kern) {
                    for (int i = 0; i < n; ++i) {
                        ggml_cuda_set_device(p->devices[i]);
                        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                        for (int k = 0; k < n; ++k) {
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), p->ev_pool[k][si.slot].ker));
                        }
                    }
                }
            } else {
                si = ggml_cuda_ar_acquire_slot_kernel(p);
            }
            const int  slot  = si.slot;
            const int  token = si.token;
            const bool last_chunk = chunk_start + (int64_t) chunk_elems == ne;

            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;  // valid for n == 2 only
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();

                char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                // Match NCCL/meta-backend semantics: inactive shards contribute
                // zeros.  On the BF16 path the F32 tensor data was already
                // zeroed up-front (above), so per-chunk zeroing isn't needed.
                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                }

                // Host staging: I write host_buf[i], read host_buf[peer], tokens in pinned memory.
                // P2P: I write into the peer's p2p_rx, read my own p2p_rx, signal in the peer's VRAM and
                // spin on my own VRAM.  The kernel is the same, only the four pointers change.
                uint8_t * wr_buf = p->p2p_kernel ? reinterpret_cast<uint8_t *>(p->p2p_rx[peer]) : p->host_buf[i].dev;
                uint8_t * rd_buf = p->p2p_kernel ? reinterpret_cast<uint8_t *>(p->p2p_rx[i])    : p->host_buf[peer].dev;
                int * arr_mine  = p->p2p_kernel ? ggml_cuda_ar_p2p_arrival_ptr(p, peer, slot, i) : ggml_cuda_ar_arrival_ptr(p, slot, i);
                int * arr_other = p->p2p_kernel ? ggml_cuda_ar_p2p_arrival_ptr(p, i, slot, peer) : ggml_cuda_ar_arrival_ptr(p, slot, peer);

                // spin bound of the kernel, in polls of ~100 ns or more each (default 2^28: 27 s at least, 0 = no bound)
                static const int64_t spin_max = (int64_t) ggml_cuda_ar_env_u64("GGML_CUDA_AR_SPIN_MAX", (uint64_t) 1 << 28);
                static int * volatile spin_fault_page = nullptr;
                int * spin_fault = spin_fault_page;

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(wr_buf + (size_t) slot * p->buf_bytes), \
                    reinterpret_cast<const T_wire *>(rd_buf + (size_t) slot * p->buf_bytes), \
                    static_cast<int>(chunk_elems), \
                    arr_mine, \
                    arr_other, \
                    token, \
                    spin_max, \
                    spin_fault)

                if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
                CUDA_CHECK(cudaGetLastError());

                if (last_chunk || gpu_wait) {
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
                }
            }
        }
    }

    return ok;
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
int ggml_cuda_ar_allreduce_start(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return -2;
}
void ggml_cuda_ar_allreduce_finish(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **, int) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}

#endif // !defined(GGML_USE_MUSA)
