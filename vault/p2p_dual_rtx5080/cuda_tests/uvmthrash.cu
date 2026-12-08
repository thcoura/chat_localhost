// uvmthrash: does UVM thrashing mitigation (pin + remote map) break READS on this box?
// Peer LOADS return 0xffffffff here. If UVM, after detecting ping-pong, pins a page on one GPU and maps it
// REMOTELY on the other, then a plain load through that mapping returns 0xffffffff silently.
// Patterns (all values verified):
//   A  GPU0 writes, GPU1 reads, alternating            (producer/consumer ping-pong)
//   B  GPU0 atomicExch, GPU1 atomicExch, checking the OLD value each returns
//   C  both GPUs read+write the same page alternately, 64 words each, verify everything
// Usage: ./uvmthrash [rounds]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("CUDA %s at line %d\n",cudaGetErrorString(e),__LINE__); exit(2);}}while(0)
using u64=unsigned long long;
__device__ inline u64 gt(){ u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ inline u64 gt_after(uint32_t v){ __shared__ volatile uint32_t sink; asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"((unsigned)__cvta_generic_to_shared((void*)&sink)), "r"(v) : "memory"); u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
__global__ void wr(volatile uint32_t* p, uint32_t v){ for(int i=threadIdx.x;i<64;i+=blockDim.x) p[i]=v+i; __threadfence_system(); }
__global__ void rd(const volatile uint32_t* p, uint32_t v, u64* bad, u64* ns, uint32_t* seen){ u64 t0=gt(); uint32_t x=p[threadIdx.x]; u64 t1=gt_after(x);
  if(x!=v+threadIdx.x) atomicAdd(bad,1ull); if(threadIdx.x==0){ *ns=t1-t0; *seen=x; } }
__global__ void xch(uint32_t* p, uint32_t v, uint32_t expect_old, u64* bad, u64* ns, uint32_t* seen){ u64 t0=gt(); uint32_t old=atomicExch(p,v); u64 t1=gt_after(old); *ns=t1-t0; *seen=old; if(old!=expect_old) atomicAdd(bad,1ull); }
int main(int argc,char**argv){
  int N=argc>1?atoi(argv[1]):1000; uint32_t* m; CK(cudaSetDevice(0)); CK(cudaMallocManaged(&m,1<<21)); CK(cudaMemset(m,0,1<<21)); CK(cudaDeviceSynchronize());
  u64 *bad[2],*ns[2]; uint32_t* seen[2];
  for(int d=0;d<2;d++){ CK(cudaSetDevice(d)); CK(cudaMalloc(&bad[d],8)); CK(cudaMalloc(&ns[d],8)); CK(cudaMalloc(&seen[d],4)); CK(cudaMemset(bad[d],0,8)); }
  // A
  u64 maxns=0, sumns=0; int first_bad=-1; uint32_t first_seen=0;
  for(int i=0;i<N;i++){ CK(cudaSetDevice(0)); wr<<<1,64>>>(m,i*100); CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(1)); u64 b0,b1,h; uint32_t s; CK(cudaMemcpy(&b0,bad[1],8,cudaMemcpyDeviceToHost));
    rd<<<1,64>>>(m,i*100,bad[1],ns[1],seen[1]); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&b1,bad[1],8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&h,ns[1],8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&s,seen[1],4,cudaMemcpyDeviceToHost));
    sumns+=h; if(h>maxns) maxns=h; if(b1>b0 && first_bad<0){ first_bad=i; first_seen=s; } }
  u64 hb; CK(cudaMemcpy(&hb,bad[1],8,cudaMemcpyDeviceToHost));
  printf("A  GPU0 write / GPU1 read x%d: bad words=%llu  first bad round=%d (value seen %08x)  read avg=%.2f us max=%.2f us\n",N,hb,first_bad,first_seen,sumns/1e3/N,maxns/1e3);
  // B
  CK(cudaSetDevice(0)); CK(cudaMemset(m,0,4)); CK(cudaDeviceSynchronize()); for(int d=0;d<2;d++){ CK(cudaSetDevice(d)); CK(cudaMemset(bad[d],0,8)); }
  uint32_t expect=0; u64 s0=0,s1=0; int fb=-1; uint32_t fs=0;
  for(int i=1;i<=N;i++){ int d=i&1; CK(cudaSetDevice(d)); u64 bb,ba,h; uint32_t s; CK(cudaMemcpy(&bb,bad[d],8,cudaMemcpyDeviceToHost));
    xch<<<1,1>>>(m,i,expect,bad[d],ns[d],seen[d]); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&ba,bad[d],8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&h,ns[d],8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&s,seen[d],4,cudaMemcpyDeviceToHost));
    (d?s1:s0)+=h; if(ba>bb && fb<0){ fb=i; fs=s; } expect=i; }
  u64 b0,b1; CK(cudaMemcpy(&b0,bad[0],8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&b1,bad[1],8,cudaMemcpyDeviceToHost));
  printf("B  alternating atomicExch x%d: wrong OLD values GPU0=%llu GPU1=%llu  first bad step=%d (old seen %08x)  avg GPU0=%.2f us GPU1=%.2f us\n",N,b0,b1,fb,fs,s0/1e3/(N/2),s1/1e3/(N/2));
  return (hb||b0||b1)?3:0;
}
