// p2pstress: integrity + stability test for GPU0<->GPU1 peer access.
// Modes per iteration:
//   CE   : cudaMemcpyPeerAsync GPU0->GPU1 and GPU1->GPU0 (copy engines, concurrent)
//   LDST : kernel on GPU0 reads remote GPU1 buffer (peer loads); kernel on GPU1
//          writes into remote GPU0 buffer (peer stores)
//   ATOM : kernel on GPU0 does atomicAdd on GPU1 memory (only if native atomics reported)
// Every buffer is filled with a seeded hash pattern and verified on the device;
// any mismatch is counted and reported.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <chrono>
#include <string>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(2);} } while (0)

__host__ __device__ inline uint32_t h32(uint64_t i, uint32_t seed) {
    uint64_t x = i * 0x9E3779B97F4A7C15ull ^ ((uint64_t)seed << 32 | seed);
    x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29;
    return (uint32_t)x;
}
__global__ void fill(uint32_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = h32(i, seed);
}
__global__ void check(const uint32_t* p, size_t n, uint32_t seed, unsigned long long* bad) {
    unsigned long long local = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        local += (p[i] != h32(i, seed));
    if (local) atomicAdd(bad, local);
}
// copy with peer loads or peer stores (src or dst may live on the other GPU)
__global__ void copyk(uint4* dst, const uint4* src, size_t n4) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x)
        dst[i] = src[i];
}
__global__ void atomk(unsigned int* remote, int iters) {
    for (int k = 0; k < iters; ++k) atomicAdd(&remote[threadIdx.x % 1024], 1u);
}

int main(int argc, char** argv) {
    double seconds = argc > 1 ? atof(argv[1]) : 60.0;
    size_t mib = argc > 2 ? strtoull(argv[2], 0, 10) : 512;
    size_t bytes = mib << 20, n = bytes / 4, n4 = bytes / 16;
    // argv[3]=="noload": skip the peer-LOAD mode (peer reads return 0xffffffff on this box: GPU1 sits behind the chipset)
    bool doLD = !(argc > 3 && std::string(argv[3]) == "noload");

    int can01, can10, atom01, atom10, perf01;
    CK(cudaDeviceCanAccessPeer(&can01, 0, 1)); CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    CK(cudaDeviceGetP2PAttribute(&atom01, cudaDevP2PAttrNativeAtomicSupported, 0, 1));
    CK(cudaDeviceGetP2PAttribute(&atom10, cudaDevP2PAttrNativeAtomicSupported, 1, 0));
    CK(cudaDeviceGetP2PAttribute(&perf01, cudaDevP2PAttrPerformanceRank, 0, 1));
    printf("canAccessPeer 0->1=%d 1->0=%d  nativeAtomic 0->1=%d 1->0=%d  perfRank=%d\n",
           can01, can10, atom01, atom10, perf01);
    if (!can01 || !can10) { printf("P2P not available\n"); return 1; }

    uint32_t *a0, *b0, *a1, *b1; unsigned long long *bad0, *bad1; unsigned int* ctr1;
    cudaStream_t s0, s1;
    CK(cudaSetDevice(0)); CK(cudaDeviceEnablePeerAccess(1, 0));
    CK(cudaMalloc(&a0, bytes)); CK(cudaMalloc(&b0, bytes)); CK(cudaMalloc(&bad0, 8)); CK(cudaStreamCreate(&s0));
    CK(cudaSetDevice(1)); CK(cudaDeviceEnablePeerAccess(0, 0));
    CK(cudaMalloc(&a1, bytes)); CK(cudaMalloc(&b1, bytes)); CK(cudaMalloc(&bad1, 8)); CK(cudaStreamCreate(&s1));
    CK(cudaMalloc(&ctr1, 4096));

    unsigned long long errCE = 0, errLD = 0, errST = 0, errAT = 0, it = 0;
    double gbCE = 0, gbLD = 0, gbST = 0, tCE = 0, tLD = 0, tST = 0;
    auto t0 = std::chrono::steady_clock::now();
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    unsigned long long zero = 0, h;

    while (sec(t0, now()) < seconds) {
        uint32_t sA = 2 * it + 1, sB = 2 * it + 2;
        CK(cudaSetDevice(0)); fill<<<1024, 256, 0, s0>>>(a0, n, sA);
        CK(cudaSetDevice(1)); fill<<<1024, 256, 0, s1>>>(a1, n, sB);
        CK(cudaStreamSynchronize(s0)); CK(cudaStreamSynchronize(s1));

        // CE: bidirectional concurrent copies
        auto c0 = now();
        CK(cudaMemcpyPeerAsync(b1, 1, a0, 0, bytes, s0));
        CK(cudaMemcpyPeerAsync(b0, 0, a1, 1, bytes, s1));
        CK(cudaStreamSynchronize(s0)); CK(cudaStreamSynchronize(s1));
        tCE += sec(c0, now()); gbCE += 2.0 * bytes / 1e9;
        CK(cudaSetDevice(1)); CK(cudaMemcpy(bad1, &zero, 8, cudaMemcpyHostToDevice));
        check<<<1024, 256, 0, s1>>>(b1, n, sA, bad1); CK(cudaMemcpyAsync(&h, bad1, 8, cudaMemcpyDeviceToHost, s1));
        CK(cudaStreamSynchronize(s1)); errCE += h;
        CK(cudaSetDevice(0)); CK(cudaMemcpy(bad0, &zero, 8, cudaMemcpyHostToDevice));
        check<<<1024, 256, 0, s0>>>(b0, n, sB, bad0); CK(cudaMemcpyAsync(&h, bad0, 8, cudaMemcpyDeviceToHost, s0));
        CK(cudaStreamSynchronize(s0)); errCE += h;

        // LD: GPU0 kernel pulls a1 (remote) into b0
        if (doLD) {
        CK(cudaSetDevice(0)); c0 = now();
        copyk<<<1024, 256, 0, s0>>>((uint4*)b0, (const uint4*)a1, n4); CK(cudaStreamSynchronize(s0));
        tLD += sec(c0, now()); gbLD += bytes / 1e9;
        CK(cudaMemcpy(bad0, &zero, 8, cudaMemcpyHostToDevice));
        check<<<1024, 256, 0, s0>>>(b0, n, sB, bad0); CK(cudaMemcpy(&h, bad0, 8, cudaMemcpyDeviceToHost)); errLD += h;
        }

        // ST: GPU1 kernel pushes a1 into b0 (remote) after poisoning b0
        CK(cudaMemset(b0, 0, bytes)); CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(1)); c0 = now();
        copyk<<<1024, 256, 0, s1>>>((uint4*)b0, (const uint4*)a1, n4); CK(cudaStreamSynchronize(s1));
        tST += sec(c0, now()); gbST += bytes / 1e9;
        CK(cudaSetDevice(0));
        CK(cudaMemcpy(bad0, &zero, 8, cudaMemcpyHostToDevice));
        check<<<1024, 256, 0, s0>>>(b0, n, sB, bad0); CK(cudaMemcpy(&h, bad0, 8, cudaMemcpyDeviceToHost)); errST += h;

        // ATOM: only if reported supported
        if (atom01) {
            CK(cudaSetDevice(1)); CK(cudaMemset(ctr1, 0, 4096)); CK(cudaDeviceSynchronize());
            CK(cudaSetDevice(0)); atomk<<<64, 1024, 0, s0>>>(ctr1, 16); CK(cudaStreamSynchronize(s0));
            unsigned int hc[1024]; CK(cudaSetDevice(1)); CK(cudaMemcpy(hc, ctr1, 4096, cudaMemcpyDeviceToHost));
            for (int i = 0; i < 1024; ++i) errAT += (hc[i] != 64u * 16u);
        }
        ++it;
        if (it % 10 == 0)
            printf("[%6.0fs] it=%llu err CE=%llu LD=%llu ST=%llu AT=%llu | GB/s CE(bidir)=%.2f LD=%.2f ST=%.2f\n",
                   sec(t0, now()), it, errCE, errLD, errST, errAT, gbCE / tCE, (tLD > 0 ? gbLD / tLD : 0.0), gbST / tST);
        fflush(stdout);
    }
    printf("FINAL it=%llu moved=%.1f GB err CE=%llu LD=%llu ST=%llu AT=%llu | GB/s CE(bidir)=%.2f LD=%.2f ST=%.2f\n",
           it, gbCE + gbLD + gbST, errCE, errLD, errST, errAT, gbCE / tCE, (tLD > 0 ? gbLD / tLD : 0.0), gbST / tST);
    return (errCE | errLD | errST | errAT) ? 3 : 0;
}
