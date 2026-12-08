// probe: what does a peer LOAD return? both directions, small buffer, known pattern.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
__global__ void ld(uint32_t* dst, const uint32_t* src, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) dst[i]=src[i];}
__global__ void fillk(uint32_t* p,int n,uint32_t base){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) p[i]=base+i;}
int main(){
  const int n=1<<20; uint32_t *src[2],*dst[2]; static uint32_t h[1<<20];
  for(int d=0;d<2;d++){cudaSetDevice(d); cudaDeviceEnablePeerAccess(1-d,0); cudaMalloc(&src[d],n*4); cudaMalloc(&dst[d],n*4);
    fillk<<<n/256,256>>>(src[d],n,0xA0000000u+(d<<24)); cudaMemset(dst[d],0x5A,n*4); cudaDeviceSynchronize();}
  int acc[2]; cudaDeviceGetP2PAttribute(&acc[0],cudaDevP2PAttrAccessSupported,0,1); cudaDeviceGetP2PAttribute(&acc[1],cudaDevP2PAttrAccessSupported,1,0);
  printf("AccessSupported 0->1=%d 1->0=%d\n",acc[0],acc[1]);
  for(int d=0;d<2;d++){ cudaSetDevice(d); ld<<<n/256,256>>>(dst[d],src[1-d],n); cudaError_t e=cudaDeviceSynchronize();
    cudaMemcpy(h,dst[d],n*4,cudaMemcpyDeviceToHost); long bad=0; for(int i=0;i<n;i++) bad+= h[i]!=0xA0000000u+((1-d)<<24)+i;
    printf("GPU%d loads from GPU%d: err=%s bad=%ld/%d  first: %08x %08x %08x %08x  expect %08x\n",d,1-d,cudaGetErrorString(e),bad,n,h[0],h[1],h[2],h[n-1],0xA0000000u+((1-d)<<24));}
}
