// mmapeak.cu: peak mma.sync throughput per precision on one GPU (RTX 5080, sm_120a).
// Each warp runs ILP independent accumulator chains in a long loop. Reports TFLOPS/TOPS and the SM clock seen.
// Build: nvcc -O3 -arch=sm_120a -o mmapeak mmapeak.cu   Run: ./mmapeak [device]
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>

#define ILP 8
#define ITERS 4096

template <int KIND> __device__ __forceinline__ void mma_op(float (&c)[ILP][4], uint32_t (&ch)[ILP][2], const uint32_t a[4], const uint32_t b[2]) {
#pragma unroll
    for (int i = 0; i < ILP; ++i) {
        if constexpr (KIND == 0) {  // f16 x f16 -> f32, m16n8k16
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        } else if constexpr (KIND == 1) {  // f16 x f16 -> f16, m16n8k16
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                         : "+r"(ch[i][0]), "+r"(ch[i][1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        } else if constexpr (KIND == 2) {  // bf16 -> f32
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        } else if constexpr (KIND == 3) {  // s8 x s8 -> s32, m16n8k32
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(*(int*)&c[i][0]), "+r"(*(int*)&c[i][1]), "+r"(*(int*)&c[i][2]), "+r"(*(int*)&c[i][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        } else if constexpr (KIND == 4) {  // e4m3 -> f32, m16n8k32
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        } else if constexpr (KIND == 5) {  // e4m3 -> f16, m16n8k32
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                         : "+r"(ch[i][0]), "+r"(ch[i][1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        } else if constexpr (KIND == 6) {  // mxf4 e2m1 block-scaled -> f32, m16n8k64
            const uint32_t sa = 0x7f7f7f7f, sb = 0x7f7f7f7f;
            asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
                         : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
        }
    }
}

template <int KIND> __global__ void k(float *out, uint32_t seed) {
    float c[ILP][4] = {};
    uint32_t ch[ILP][2] = {};
    uint32_t a[4], b[2];
    for (int i = 0; i < 4; ++i) a[i] = seed * (threadIdx.x + 1 + i) & 0x3c003c00u;
    for (int i = 0; i < 2; ++i) b[i] = seed * (threadIdx.x + 7 + i) & 0x3c003c00u;
    for (int it = 0; it < ITERS; ++it) mma_op<KIND>(c, ch, a, b);
    float s = 0;
    for (int i = 0; i < ILP; ++i) s += c[i][0] + c[i][1] + c[i][2] + c[i][3] + __uint_as_float(ch[i][0]) + __uint_as_float(ch[i][1]);
    if (s == 1234.5f) out[0] = s;  // keep results alive
}

template <int KIND> void run(const char *name, double flop_per_mma, int dev) {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
    float *out; cudaMalloc(&out, 4);
    const int blocks = p.multiProcessorCount * 4, threads = 256;
    k<KIND><<<blocks, threads>>>(out, 3u);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e30f;
    for (int r = 0; r < 5; ++r) {
        cudaEventRecord(e0);
        for (int l = 0; l < 10; ++l) k<KIND><<<blocks, threads>>>(out, 3u + r);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
    }
    cudaError_t err = cudaGetLastError();
    const double mmas = 10.0 * blocks * (threads / 32) * (double)ITERS * ILP;
    int clk = 0; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev);
    printf("%-26s %8.1f T(FL)OPS  (%s)\n", name, mmas * flop_per_mma / (best * 1e-3) / 1e12, err == cudaSuccess ? "ok" : cudaGetErrorString(err));
    cudaFree(out);
}

int main(int argc, char **argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    cudaSetDevice(dev);
    cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
    printf("device %d %s, %d SMs\n", dev, p.name, p.multiProcessorCount);
    run<0>("f16 x f16 -> f32  k16", 2.0 * 16 * 8 * 16, dev);
    run<1>("f16 x f16 -> f16  k16", 2.0 * 16 * 8 * 16, dev);
    run<2>("bf16 x bf16 -> f32 k16", 2.0 * 16 * 8 * 16, dev);
    run<3>("s8 x s8 -> s32    k32", 2.0 * 16 * 8 * 32, dev);
    run<4>("e4m3 -> f32       k32", 2.0 * 16 * 8 * 32, dev);
    run<5>("e4m3 -> f16       k32", 2.0 * 16 * 8 * 32, dev);
    run<6>("mxf4 e2m1 -> f32  k64", 2.0 * 16 * 8 * 64, dev);
    return 0;
}
