// arbench: 2-GPU in-place SUM all-reduce, two exchange schemes, same kernel shape, verified results.
//
//   HOST  : each GPU stores its vector into a pinned host buffer, fences, stores an arrival flag in host
//           memory; waits for the peer's flag (host memory); reads the peer vector from host memory; sums.
//           Same idea as llama.cpp's internal chunked all-reduce (ggml-cuda/allreduce.cu).
//   P2P   : each GPU stores its vector DIRECTLY into the peer's receive buffer (peer store), fences, stores the
//           arrival flag into the PEER's memory; waits on its LOCAL flag; sums reading only local memory.
//           No peer load anywhere (peer loads are broken on this box).
//
// Each CUDA block owns one contiguous chunk and its own flag, so no grid-wide sync is needed.
// Two timing modes:
//   loop   : one launch runs ITER all-reduces back to back  -> per-all-reduce cost without launch overhead
//   launch : one all-reduce per kernel launch, ITER launches -> includes launch + sync cost
// Usage: ./arbench
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <chrono>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("CUDA %s at line %d\n",cudaGetErrorString(e),__LINE__); exit(2);}}while(0)

const int MAXB = 128;
// spin guard: a flag wait longer than 5 s sets g_timeout and gives up (no hung kernel on a protocol bug)
__device__ unsigned g_timeout = 0;
__device__ inline unsigned long long gtimer(){ unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// vec: this GPU's data (in/out). send: where my vector goes (peer GPU memory for P2P, my host slot for HOST).
// recv: where the peer's vector arrives (my GPU memory for P2P, peer host slot for HOST).
// flag_out: flag I set (peer memory for P2P, my host flags for HOST). flag_in: flag I wait on.
__global__ void allreduce(float* vec, float* send, const float* recv, volatile unsigned* flag_out, volatile unsigned* flag_in,
                          size_t n, int iters, unsigned seq0, float peer_scale) {
  size_t chunk = (n + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * chunk, hi = min(n, lo + chunk);
  for (int it = 0; it < iters; ++it) {
    unsigned seq = seq0 + it;
    size_t slot = (seq & 1u) * n;   // double buffer: the peer may still read the previous slot
    for (size_t i = lo + threadIdx.x; i < hi; i += blockDim.x) send[slot + i] = vec[i];
    __threadfence_system(); __syncthreads();
    if (threadIdx.x == 0) flag_out[blockIdx.x] = seq;
    if (threadIdx.x == 0) { unsigned long long t0 = gtimer();
      // wait until the peer reached AT LEAST this round: it may already be one round ahead and have
      // overwritten the flag with seq+1 (waiting for == seq would then spin forever)
      while ((int)(flag_in[blockIdx.x] - seq) < 0) { if (gtimer() - t0 > 5000000000ull) { atomicAdd(&g_timeout, 1u); break; } } }
    __syncthreads();
    // sum; then scale back so the vector stays bounded across iterations (verification uses the known fixed point)
    for (size_t i = lo + threadIdx.x; i < hi; i += blockDim.x) vec[i] = (vec[i] + ((volatile const float*)recv)[slot + i]) * peer_scale;
    __syncthreads();
  }
}
// GPU d starts with an even integer pattern; after the first (a+b)*0.5 both hold the exact mean (fixed point)
__device__ __host__ inline float pat(size_t i, int d){ return d == 0 ? (float)(2 * (i % 1000)) : (float)(2 * (i % 7)); }
__device__ __host__ inline float mean_pat(size_t i){ return (pat(i,0) + pat(i,1)) * 0.5f; }
__global__ void initk(float* v, size_t n, int d){ for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) v[i]=pat(i,d); }
__global__ void checkk(const float* v, size_t n, unsigned long long* bad){ unsigned long long l=0; for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) l+=(v[i]!=mean_pat(i)); if(l) atomicAdd(bad,l); }

struct Setup { float* vec[2]; float* send[2]; const float* recv[2]; unsigned* fout[2]; unsigned* fin[2]; };

int main(int argc, char** argv) {
  setvbuf(stdout, NULL, _IONBF, 0);
  int only_s = argc > 1 ? atoi(argv[1]) : -1; long only_n = argc > 2 ? atol(argv[2]) : -1;
  const size_t MAXN = 4ull << 20;  // 4M floats = 16 MiB
  float *vec[2], *p2p_rx[2]; unsigned *p2p_flag[2]; float* host_slot[2]; unsigned* host_flag[2];
  for (int d = 0; d < 2; ++d) {
    CK(cudaSetDevice(d)); cudaDeviceEnablePeerAccess(1 - d, 0);
    CK(cudaMalloc(&vec[d], MAXN * 4)); CK(cudaMalloc(&p2p_rx[d], 2 * MAXN * 4)); CK(cudaMalloc(&p2p_flag[d], MAXB * 4)); CK(cudaMemset(p2p_flag[d], 0, MAXB * 4));
  }
  for (int d = 0; d < 2; ++d) {
    CK(cudaHostAlloc(&host_slot[d], 2 * MAXN * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&host_flag[d], MAXB * 4, cudaHostAllocMapped | cudaHostAllocPortable)); for (int i = 0; i < MAXB; ++i) host_flag[d][i] = 0;
  }
  cudaStream_t st[2]; for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamCreateWithFlags(&st[d], cudaStreamNonBlocking)); }
  unsigned long long* bad[2]; for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMalloc(&bad[d], 8)); }

  Setup S[2];  // [0]=HOST, [1]=P2P
  for (int d = 0; d < 2; ++d) {
    S[0].vec[d] = vec[d]; S[0].send[d] = host_slot[d]; S[0].recv[d] = host_slot[1 - d]; S[0].fout[d] = host_flag[d]; S[0].fin[d] = host_flag[1 - d];
    S[1].vec[d] = vec[d]; S[1].send[d] = p2p_rx[1 - d]; S[1].recv[d] = p2p_rx[d];     S[1].fout[d] = p2p_flag[1 - d]; S[1].fin[d] = p2p_flag[d];
  }
  const char* names[2] = {"HOST (llama.cpp style)", "P2P write"};
  unsigned seq[2] = {1, 1};
  printf("%-24s %10s %6s | %14s %10s | %14s %10s | %s\n", "scheme", "bytes", "blocks", "loop us/AR", "GB/s", "launch us/AR", "GB/s", "verify");
  for (size_t n : {5120ul, 65536ul, 262144ul, 2621440ul}) {
    int blocks = n <= 5120 ? 1 : (n <= 65536 ? 8 : (n <= 262144 ? 32 : 128));
    if (getenv("ARB_BLOCKS")) blocks = atoi(getenv("ARB_BLOCKS"));
    if (only_n >= 0 && (long)n != only_n) continue;
    for (int s = 0; s < 2; ++s) {
      if (only_s >= 0 && s != only_s) continue;
      for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); initk<<<256, 256, 0, st[d]>>>(vec[d], n, d); CK(cudaStreamSynchronize(st[d])); }
      int ITER = n <= 65536 ? 2000 : 200; if (getenv("ARB_ITER")) ITER = atoi(getenv("ARB_ITER"));
      auto t0 = std::chrono::steady_clock::now();
      for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); allreduce<<<blocks, 256, 0, st[d]>>>(S[s].vec[d], S[s].send[d], S[s].recv[d], S[s].fout[d], S[s].fin[d], n, ITER, seq[s], 0.5f); }
      for (int d = 0; d < 2; ++d) CK(cudaStreamSynchronize(st[d]));
      double loop_us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6 / ITER; seq[s] += ITER;
      int L = n <= 65536 ? 500 : 100; if (getenv("ARB_ITER")) L = atoi(getenv("ARB_ITER"));
      t0 = std::chrono::steady_clock::now();
      for (int k = 0; k < L; ++k) {
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); allreduce<<<blocks, 256, 0, st[d]>>>(S[s].vec[d], S[s].send[d], S[s].recv[d], S[s].fout[d], S[s].fin[d], n, 1, seq[s], 0.5f); }
        seq[s] += 1;
      }
      for (int d = 0; d < 2; ++d) CK(cudaStreamSynchronize(st[d]));
      double launch_us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6 / L;
      unsigned long long hb = 0, tot = 0;
      for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemset(bad[d], 0, 8)); checkk<<<256, 256>>>(vec[d], n, bad[d]); CK(cudaMemcpy(&hb, bad[d], 8, cudaMemcpyDeviceToHost)); tot += hb; }
      unsigned to = 0, tt = 0; for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaMemcpyFromSymbol(&tt, g_timeout, 4)); to += tt; unsigned z = 0; CK(cudaMemcpyToSymbol(g_timeout, &z, 4)); }
      printf("%-24s %10zu %6d | %14.2f %10.2f | %14.2f %10.2f | %s%s\n", names[s], n * 4, blocks, loop_us, n * 4 / loop_us / 1e3, launch_us, n * 4 / launch_us / 1e3, tot ? "WRONG" : "ok", to ? "  TIMEOUTS" : "");
    }
  }
  return 0;
}
