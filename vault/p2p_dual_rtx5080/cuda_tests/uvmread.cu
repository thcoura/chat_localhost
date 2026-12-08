// uvmread: can CUDA managed memory (UVM) act as a transparent "read shim" when direct peer LOADS are broken?
// Data is written on GPU0, then a kernel on GPU1 READS it through the same pointer.
// If UVM migrates/duplicates the page with the copy engine (works here), the data is correct.
// If UVM maps the page remotely (direct peer load), the read returns 0xffffffff.
// Modes: default | readmostly | accessedby | prefetch
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("CUDA %s at line %d\n",cudaGetErrorString(e),__LINE__); return 2;}}while(0)
__global__ void fillk(uint32_t* p,size_t n,uint32_t s){for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) p[i]=s+(uint32_t)i;}
__global__ void readk(const uint32_t* p,size_t n,uint32_t s,unsigned long long* bad,unsigned int* firstval){
  unsigned long long l=0; for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x){uint32_t v=p[i]; if(i==0)*firstval=v; l+=(v!=s+(uint32_t)i);} if(l) atomicAdd(bad,l);}
int run(const char* mode){
  const size_t B=256<<20, n=B/4; uint32_t* m; unsigned long long* bad; unsigned int* fv;
  CK(cudaSetDevice(0)); CK(cudaMallocManaged(&m,B));
  cudaMemLocation g0{cudaMemLocationTypeDevice,0}, g1{cudaMemLocationTypeDevice,1};
  CK(cudaMemPrefetchAsync(m,B,g0,0,0)); CK(cudaDeviceSynchronize());
  fillk<<<1024,256>>>(m,n,0x12340000u); CK(cudaDeviceSynchronize());
  if(!strcmp(mode,"readmostly")) CK(cudaMemAdvise(m,B,cudaMemAdviseSetReadMostly,g1));
  if(!strcmp(mode,"accessedby")) CK(cudaMemAdvise(m,B,cudaMemAdviseSetAccessedBy,g1));
  CK(cudaSetDevice(1)); CK(cudaMallocManaged(&bad,8)); CK(cudaMallocManaged(&fv,4));
  CK(cudaMemPrefetchAsync(bad,8,g1,0,0)); CK(cudaMemPrefetchAsync(fv,4,g1,0,0)); CK(cudaMemset(bad,0,8)); CK(cudaDeviceSynchronize());
  auto t=std::chrono::steady_clock::now();
  if(!strcmp(mode,"prefetch")) CK(cudaMemPrefetchAsync(m,B,g1,0,0));
  readk<<<1024,256>>>(m,n,0x12340000u,bad,fv); CK(cudaDeviceSynchronize());
  double s=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
  // second pass: pages now local (or still remote)?
  auto t2=std::chrono::steady_clock::now(); unsigned long long b1=*bad; *bad=0; CK(cudaMemPrefetchAsync(bad,8,g1,0,0));
  readk<<<1024,256>>>(m,n,0x12340000u,bad,fv); CK(cudaDeviceSynchronize());
  double s2=std::chrono::duration<double>(std::chrono::steady_clock::now()-t2).count();
  printf("  %-11s 1st read on GPU1: bad=%llu/%zu first=%08x  %.1f ms (%.2f GB/s) | 2nd read: bad=%llu %.2f ms\n",mode,b1,n,*fv,s*1e3,B/s/1e9,*bad,s2*1e3);
  cudaFree(m); cudaFree(bad); cudaFree(fv); return 0;
}
int main(){ int pma=0; cudaDeviceGetAttribute(&pma,cudaDevAttrPageableMemoryAccess,0); int cma=0; cudaDeviceGetAttribute(&cma,cudaDevAttrConcurrentManagedAccess,0);
  printf("concurrentManagedAccess=%d pageableMemoryAccess=%d\n",cma,pma);
  for(const char* m: {"default","readmostly","prefetch","accessedby"}) run(m); }
