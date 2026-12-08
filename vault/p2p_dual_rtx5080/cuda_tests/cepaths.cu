// cepaths: which copy-engine API paths return correct data over the P2P link?
// Peer READS are broken on this box (return 0xffffffff); a "pull" copy would be silently wrong.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);return 2;}}while(0)
__global__ void fillk(uint32_t* p,size_t n,uint32_t s){size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; for(;i<n;i+=(size_t)gridDim.x*blockDim.x) p[i]=s^(uint32_t)(i*2654435761u);}
__global__ void chk(const uint32_t* p,size_t n,uint32_t s,unsigned long long* bad){size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; unsigned long long l=0; for(;i<n;i+=(size_t)gridDim.x*blockDim.x) l+=p[i]!=(s^(uint32_t)(i*2654435761u)); if(l) atomicAdd(bad,l);}
uint32_t *src[2],*dst[2]; unsigned long long* bad[2]; cudaStream_t st[2]; const size_t B=64<<20, N=B/4;
int verify(int d,uint32_t s,const char* name){unsigned long long h=0; cudaSetDevice(d); cudaMemset(bad[d],0,8); chk<<<512,256>>>(dst[d],N,s,bad[d]); cudaMemcpy(&h,bad[d],8,cudaMemcpyDeviceToHost); printf("  %-62s %s (bad=%llu)\n",name,h?"WRONG":"ok",h); return h!=0;}
void prep(uint32_t s){for(int d=0;d<2;d++){cudaSetDevice(d); fillk<<<512,256>>>(src[d],N,s+d); cudaMemset(dst[d],0,B); cudaDeviceSynchronize();}}
int main(){
  for(int d=0;d<2;d++){CK(cudaSetDevice(d)); cudaDeviceEnablePeerAccess(1-d,0); CK(cudaMalloc(&src[d],B)); CK(cudaMalloc(&dst[d],B)); CK(cudaMalloc(&bad[d],8)); CK(cudaStreamCreate(&st[d]));}
  for(int to=0;to<2;to++){int from=1-to; printf("GPU%d -> GPU%d\n",from,to); uint32_t s=100+to*10;
    prep(s); cudaSetDevice(from); CK(cudaMemcpyPeerAsync(dst[to],to,src[from],from,B,st[from])); CK(cudaStreamSynchronize(st[from])); verify(to,s+from,"memcpyPeerAsync, stream on SOURCE gpu");
    prep(s); cudaSetDevice(to);   CK(cudaMemcpyPeerAsync(dst[to],to,src[from],from,B,st[to]));   CK(cudaStreamSynchronize(st[to]));   verify(to,s+from,"memcpyPeerAsync, stream on DESTINATION gpu");
    prep(s); cudaSetDevice(from); CK(cudaMemcpyAsync(dst[to],src[from],B,cudaMemcpyDefault,st[from])); CK(cudaStreamSynchronize(st[from])); verify(to,s+from,"memcpyAsync(Default/UVA), stream on SOURCE gpu");
    prep(s); cudaSetDevice(to);   CK(cudaMemcpyAsync(dst[to],src[from],B,cudaMemcpyDefault,st[to]));   CK(cudaStreamSynchronize(st[to]));   verify(to,s+from,"memcpyAsync(Default/UVA), stream on DESTINATION gpu");
    prep(s); cudaSetDevice(to);   CK(cudaMemcpyPeer(dst[to],to,src[from],from,B)); verify(to,s+from,"memcpyPeer sync, current=DESTINATION");
    prep(s); cudaSetDevice(from); CK(cudaMemcpy(dst[to],src[from],B,cudaMemcpyDefault)); verify(to,s+from,"memcpy sync (Default/UVA), current=SOURCE");
  }
}
