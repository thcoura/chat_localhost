// bidir: where does bidirectional throughput between the two GPUs go?
// Each "lane" is one transfer direction driven by one engine, run alone and concurrently with others.
//   ce  : cudaMemcpyPeerAsync on the SOURCE gpu stream (copy engine, posted writes)
//   sm  : kernel on the source gpu storing into the peer buffer (SM posted writes), <blocks> configurable
//   d2h / h2d : pinned host memory copies on one gpu (same physical link, no peer forwarding)
// Usage: ./bidir <MiB per transfer> <iterations> <test...>
//   test = lane[+lane...]  lane = ce01 ce10 sm01[:blocks] sm10[:blocks] d2h0 h2d0 d2h1 h2d1
// Prints per lane GB/s measured by events over its own stream span, and the concurrent overlap.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("CUDA %s line %d\n",cudaGetErrorString(e),__LINE__);exit(2);}}while(0)
__global__ void pushk(uint4* dst, const uint4* src, size_t n4){
  for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n4;i+=(size_t)gridDim.x*blockDim.x) dst[i]=src[i];}
__global__ void spin(volatile int* flag){ while(*flag==0){} }

size_t B; int IT;
char *loc[2], *rx[2], *host[2];
struct Lane { std::string name; int dev; cudaStream_t st; cudaEvent_t a,b; int kind; int peer; int blocks; std::vector<cudaEvent_t> ev; };

int main(int argc, char** argv){
  if(argc<4){printf("usage: %s MiB iters test...\n",argv[0]);return 1;}
  B=(size_t)atof(argv[1])*(1<<20); IT=atoi(argv[2]);
  for(int d=0;d<2;d++){CK(cudaSetDevice(d)); cudaDeviceEnablePeerAccess(1-d,0); cudaGetLastError();
    CK(cudaMalloc(&loc[d],B)); CK(cudaMalloc(&rx[d],B)); CK(cudaMemset(loc[d],d+1,B)); CK(cudaHostAlloc(&host[d],B,cudaHostAllocPortable));}
  int* flag; CK(cudaHostAlloc(&flag,4,cudaHostAllocMapped|cudaHostAllocPortable));
  for(int t=3;t<argc;t++){
    std::vector<Lane> L; std::string spec=argv[t]; size_t p=0;
    while(p<spec.size()){ size_t q=spec.find('+',p); if(q==std::string::npos) q=spec.size(); std::string s=spec.substr(p,q-p); p=q+1;
      Lane l; l.name=s; l.blocks=0; std::string base=s; size_t c=s.find(':'); if(c!=std::string::npos){l.blocks=atoi(s.c_str()+c+1); base=s.substr(0,c);}
      if(base=="ce01"){l.kind=0;l.dev=0;l.peer=1;} else if(base=="ce10"){l.kind=0;l.dev=1;l.peer=0;}
      else if(base=="sm01"){l.kind=1;l.dev=0;l.peer=1;} else if(base=="sm10"){l.kind=1;l.dev=1;l.peer=0;}
      else if(base=="d2h0"){l.kind=2;l.dev=0;} else if(base=="d2h1"){l.kind=2;l.dev=1;}
      else if(base=="h2d0"){l.kind=3;l.dev=0;} else if(base=="h2d1"){l.kind=3;l.dev=1;}
      else {printf("bad lane %s\n",s.c_str()); return 1;}
      if(l.kind==1 && !l.blocks) l.blocks=168;
      CK(cudaSetDevice(l.dev)); CK(cudaStreamCreateWithFlags(&l.st,cudaStreamNonBlocking)); CK(cudaEventCreate(&l.a)); CK(cudaEventCreate(&l.b)); l.ev.resize(IT); for(auto& ee:l.ev) CK(cudaEventCreate(&ee));
      L.push_back(l); }
    // all lanes wait on a host flag so they start together
    *flag=0;
    for(auto& l:L){ CK(cudaSetDevice(l.dev)); int* df; CK(cudaHostGetDevicePointer(&df,flag,0)); spin<<<1,1,0,l.st>>>(df); CK(cudaEventRecord(l.a,l.st));
      for(int i=0;i<IT;i++){
        if(l.kind==0) CK(cudaMemcpyPeerAsync(rx[l.peer],l.peer,loc[l.dev],l.dev,B,l.st));
        else if(l.kind==1) pushk<<<l.blocks,256,0,l.st>>>((uint4*)rx[l.peer],(const uint4*)loc[l.dev],B/16);
        else if(l.kind==2) CK(cudaMemcpyAsync(host[l.dev],loc[l.dev],B,cudaMemcpyDeviceToHost,l.st));
        else CK(cudaMemcpyAsync(rx[l.dev],host[l.dev],B,cudaMemcpyHostToDevice,l.st));
        CK(cudaEventRecord(l.ev[i],l.st)); }
      CK(cudaEventRecord(l.b,l.st)); }
    __sync_synchronize(); *flag=1;
    for(auto& l:L){CK(cudaSetDevice(l.dev)); CK(cudaStreamSynchronize(l.st));}
    double agg=0; printf("%-28s",spec.c_str());
    for(auto& l:L){ float ms; CK(cudaEventElapsedTime(&ms,l.a,l.b)); double g=(double)B*IT/ms/1e6; agg+=g; printf("  %s %6.2f GB/s",l.name.c_str(),g); }
    if(L.size()>1){ printf("  | sum %6.2f",agg);
      // rate inside the common window: each lane timed from its own start event (all released by the same host flag)
      double wend=1e30; std::vector<std::vector<float>> T(L.size());
      for(size_t k=0;k<L.size();k++){ for(int i=0;i<IT;i++){float ms; CK(cudaEventElapsedTime(&ms,L[k].a,L[k].ev[i])); T[k].push_back(ms);} if(T[k].back()<wend) wend=T[k].back(); }
      double ws=0.25*wend, we=0.95*wend; double cs=0;
      printf("  | overlap[%.0f-%.0f ms]",ws,we);
      for(size_t k=0;k<L.size();k++){ int n=0; for(float t:T[k]) if(t>ws && t<=we) n++; double g=(double)B*n/((we-ws))/1e6; cs+=g; printf(" %s %5.2f",L[k].name.c_str(),g);} printf(" sum %5.2f",cs); }
    printf("\n");
    for(auto& l:L){cudaSetDevice(l.dev); for(auto e:l.ev) cudaEventDestroy(e); cudaStreamDestroy(l.st); cudaEventDestroy(l.a); cudaEventDestroy(l.b);}
  }
}
