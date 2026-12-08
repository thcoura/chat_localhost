// remoteget: emulate a remote READ using only P2P WRITES (peer loads are broken on this box).
//
// THEORY OF OPERATION
//   "Requester" = GPU that wants data. "Owner" = GPU that holds the data.
//   1. Requester kernel STORES a request {offset, length, seq} into a mailbox that lives in the
//      OWNER's memory (peer store = works).
//   2. A resident "server" kernel on the owner polls its LOCAL mailbox, then STORES the requested
//      bytes into the requester's landing buffer (peer store), fences, and STORES seq into a
//      "done" flag in the REQUESTER's memory (peer store).
//   3. Requester spins on its LOCAL done flag, then reads the landing buffer locally.
//   No peer load happens anywhere. Every get() is verified against the expected pattern.
// Usage: ./remoteget <requester_dev> <owner_dev>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("CUDA %s at line %d\n",cudaGetErrorString(e),__LINE__); exit(2);}}while(0)

struct Mailbox { volatile unsigned long long offset_words, length_words; volatile unsigned int seq; };
const unsigned int STOP = 0xFFFFFFFFu;
__device__ inline unsigned long long gtimer(){ unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
const unsigned long long SERVER_IDLE_NS = 30000000000ull;  // server exits after 30 s without requests (no orphan kernel)
const unsigned long long GET_TIMEOUT_NS = 2000000000ull;   // a single get that takes >2 s is counted as failed
__host__ __device__ inline uint32_t pat(uint64_t i){ return 0xC0DE0000u ^ (uint32_t)(i * 2654435761u); }

__global__ void fillk(uint32_t* p, size_t n){ for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) p[i]=pat(i); }

// owner side: resident, one block
__global__ void server(Mailbox* local_mb, const uint32_t* local_data, uint32_t* remote_landing, volatile unsigned int* remote_done){
  __shared__ unsigned long long off, len; __shared__ unsigned int seq; unsigned int last = 0;
  for(;;){
    if(threadIdx.x==0){ unsigned int s; unsigned long long t0=gtimer(); do { s = local_mb->seq; if(gtimer()-t0 > SERVER_IDLE_NS){ s = STOP; break; } } while(s == last); __threadfence(); seq = s; off = local_mb->offset_words; len = local_mb->length_words; }
    __syncthreads();
    if(seq == STOP) return;
    for(unsigned long long i=threadIdx.x;i<len;i+=blockDim.x) remote_landing[i] = local_data[off+i];  // peer STORE
    __threadfence_system(); __syncthreads();
    if(threadIdx.x==0){ *remote_done = seq; }                                                    // peer STORE
    last = seq; __syncthreads();
  }
}

// requester side: issues gets of a given size, measures round trip, verifies
__global__ void requester(Mailbox* remote_mb, volatile unsigned int* local_done, const uint32_t* local_landing,
                          unsigned long long len_words, unsigned long long data_words, int iters, unsigned int seq0,
                          unsigned long long* bad, unsigned long long* ns_total){
  __shared__ unsigned long long off; unsigned long long t_sum = 0, my_bad = 0;
  for(int k=0;k<iters;k++){
    unsigned int seq = seq0 + k;
    if(threadIdx.x==0){
      off = ((unsigned long long)k * 7919ull * 1024ull) % (data_words - len_words);
      unsigned long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      remote_mb->offset_words = off; remote_mb->length_words = len_words;   // peer STORE
      __threadfence_system();
      remote_mb->seq = seq;                                                  // peer STORE (publish)
      while(*local_done != seq) { if(gtimer()-t0 > GET_TIMEOUT_NS){ my_bad += len_words; break; } }  // LOCAL load
      unsigned long long t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
      t_sum += t1 - t0; __threadfence();
    }
    __syncthreads();
    for(unsigned long long i=threadIdx.x;i<len_words;i+=blockDim.x) my_bad += (local_landing[i] != pat(off+i));  // LOCAL loads
    __syncthreads();
  }
  if(my_bad) atomicAdd(bad, my_bad);
  if(threadIdx.x==0) *ns_total = t_sum;
}

int main(int argc,char**argv){
  int R = argc>1?atoi(argv[1]):0, O = argc>2?atoi(argv[2]):1;
  const size_t DATA_WORDS = 64ull<<20;   // 256 MiB on the owner
  const size_t MAX_LEN = 4ull<<20;       // 16 MiB max landing
  uint32_t *data, *landing; Mailbox* mb; unsigned int* done; unsigned long long *bad, *ns;
  CK(cudaSetDevice(O)); CK(cudaDeviceEnablePeerAccess(R,0)); CK(cudaMalloc(&data,DATA_WORDS*4)); CK(cudaMalloc(&mb,sizeof(Mailbox))); CK(cudaMemset(mb,0,sizeof(Mailbox)));
  fillk<<<1024,256>>>(data,DATA_WORDS); CK(cudaDeviceSynchronize());
  CK(cudaSetDevice(R)); CK(cudaDeviceEnablePeerAccess(O,0)); CK(cudaMalloc(&landing,MAX_LEN*4)); CK(cudaMalloc(&done,4)); CK(cudaMemset(done,0,4));
  CK(cudaMalloc(&bad,8)); CK(cudaMalloc(&ns,8));
  cudaStream_t so; CK(cudaSetDevice(O)); CK(cudaStreamCreateWithFlags(&so,cudaStreamNonBlocking));
  server<<<1,512,0,so>>>(mb,data,landing,done);
  printf("requester=GPU%d owner=GPU%d  (get = request by peer store, reply by peer store, no peer load)\n",R,O);
  printf("  %10s %8s %12s %12s %10s\n","bytes","gets","avg_us","GB/s","bad_words");
  unsigned int seq = 1; int ok = 1;
  for(size_t lw : {1ull, 16ull, 256ull, 4096ull, 65536ull, 1ull<<20, 4ull<<20}){
    int iters = lw <= 4096 ? 2000 : (lw <= 65536 ? 200 : 20);
    CK(cudaSetDevice(R)); CK(cudaMemset(bad,0,8));
    requester<<<1,512>>>(mb,done,landing,lw,DATA_WORDS,iters,seq,bad,ns); CK(cudaDeviceSynchronize());
    unsigned long long hb, hn; CK(cudaMemcpy(&hb,bad,8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&hn,ns,8,cudaMemcpyDeviceToHost));
    double avg_us = hn/1e3/iters; printf("  %10zu %8d %12.2f %12.2f %10llu\n", lw*4, iters, avg_us, lw*4/(avg_us*1e3), hb);
    ok &= hb==0; seq += iters;
  }
  // stop the server: publish STOP through the same peer-store path
  CK(cudaSetDevice(R)); { Mailbox h{0,0,STOP}; CK(cudaMemcpy(mb,&h,sizeof(Mailbox),cudaMemcpyDefault)); }
  CK(cudaSetDevice(O)); CK(cudaStreamSynchronize(so));
  printf("%s\n", ok ? "ALL GETS VERIFIED" : "DATA ERRORS");
  return ok?0:3;
}
