// storedir: kernel PEER STORES in BOTH directions, verified on the destination GPU.
//   GPUa kernel reads its LOCAL buffer and STORES into GPUb memory (push). No peer load anywhere.
//   Destination is poisoned first, filled with a per-iteration seeded pattern, then checked
//   on the destination GPU itself (local reads only).
// Usage: ./storedir <seconds> <MiB>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <chrono>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){fprintf(stderr,"CUDA %s at line %d\n",cudaGetErrorString(e),__LINE__); exit(2);}}while(0)
__host__ __device__ inline uint32_t pat(uint64_t i, uint32_t seed){ uint64_t x=i*0x9E3779B97F4A7C15ull^seed; x^=x>>31; x*=0xBF58476D1CE4E5B9ull; return (uint32_t)(x^(x>>29)); }
__global__ void fillk(uint32_t* p,size_t n,uint32_t s){for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) p[i]=pat(i,s);}
__global__ void pushk(uint4* remote_dst,const uint4* local_src,size_t n4){for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n4;i+=(size_t)gridDim.x*blockDim.x) remote_dst[i]=local_src[i];}
__global__ void chk(const uint32_t* p,size_t n,uint32_t s,unsigned long long* bad){unsigned long long l=0; for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) l+=(p[i]!=pat(i,s)); if(l) atomicAdd(bad,l);}
int main(int argc,char**argv){
  double secs=argc>1?atof(argv[1]):30; size_t B=(argc>2?strtoull(argv[2],0,10):256)<<20, n=B/4, n4=B/16;
  uint32_t *src[2],*dst[2]; unsigned long long* bad[2];
  for(int d=0;d<2;d++){CK(cudaSetDevice(d)); CK(cudaDeviceEnablePeerAccess(1-d,0)); CK(cudaMalloc(&src[d],B)); CK(cudaMalloc(&dst[d],B)); CK(cudaMalloc(&bad[d],8));}
  unsigned long long err[2]={0,0}, it=0; double gb[2]={0,0}, t[2]={0,0};
  auto now=[]{return std::chrono::steady_clock::now();}; auto sec=[](auto a,auto b){return std::chrono::duration<double>(b-a).count();};
  auto t0=now();
  while(sec(t0,now())<secs){
    for(int from=0;from<2;from++){ int to=1-from; uint32_t s=(uint32_t)(it*2+from+1);
      CK(cudaSetDevice(to)); CK(cudaMemset(dst[to],0xA5,B)); CK(cudaDeviceSynchronize());
      CK(cudaSetDevice(from)); fillk<<<1024,256>>>(src[from],n,s); CK(cudaDeviceSynchronize());
      auto c=now(); pushk<<<1024,256>>>((uint4*)dst[to],(const uint4*)src[from],n4); CK(cudaDeviceSynchronize()); t[from]+=sec(c,now()); gb[from]+=B/1e9;
      CK(cudaSetDevice(to)); unsigned long long h=0; CK(cudaMemset(bad[to],0,8)); chk<<<1024,256>>>(dst[to],n,s,bad[to]); CK(cudaMemcpy(&h,bad[to],8,cudaMemcpyDeviceToHost)); err[from]+=h; }
    if(++it%20==0) printf("[%5.0fs] it=%llu  GPU0->GPU1 store err=%llu %.2f GB/s | GPU1->GPU0 store err=%llu %.2f GB/s\n",sec(t0,now()),it,err[0],gb[0]/t[0],err[1],gb[1]/t[1]);
  }
  printf("FINAL it=%llu  GPU0->GPU1 store: err=%llu (%.1f GB verified) %.2f GB/s | GPU1->GPU0 store: err=%llu (%.1f GB verified) %.2f GB/s\n",it,err[0],gb[0],gb[0]/t[0],err[1],gb[1],gb[1]/t[1]);
  return (err[0]||err[1])?3:0;
}
