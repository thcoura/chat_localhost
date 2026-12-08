// uvmlat: latency / granularity / throughput metrics of CUDA managed memory (UVM) faults between two GPUs,
// on a box where direct peer LOADS are broken (so UVM must MIGRATE pages; remote mapping is never used here).
//
// GLOSSARY
//   resident GPU  = GPU whose memory currently holds the page (here: "owner", default GPU0)
//   faulting GPU  = GPU whose kernel touches a page that is not resident on it (default GPU1)
//   fault latency = time one thread waits on a load from a non-resident page (page fault -> host UVM driver
//                   -> copy engine migration -> remap -> retry). Measured inside the kernel with %globaltimer.
//   granularity   = how many bytes come along with one fault (UVM migrates in 4 KiB..2 MiB chunks).
//
// EXPERIMENTS (each prints one block)
//   E1 first-touch fault latency, one touch per 2 MiB region (cold region each time)
//   E2 migration granularity: after one fault at offset 0, latency of touches at increasing offsets in the same 2 MiB
//   E3 random 4 KiB-aligned touches over 1 GiB (scattered faults)
//   E4 ping-pong: GPU0 and GPU1 alternately WRITE the same word (page migrates back and forth every step)
//   E5 read-mostly: page duplicated on both GPUs, then the owner writes (copies invalidated), then GPU1 reads
//   E6 cudaMemPrefetchAsync wall time vs size
//   E7 bulk read throughput by many threads, without and with prefetch, vs size
//   E8 reference: host-issued cudaMemcpyPeerAsync latency for small sizes (copy engine, no UVM)
// Usage: ./uvmlat [owner_dev faulting_dev]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("CUDA %s at line %d\n",cudaGetErrorString(e),__LINE__); exit(2);}}while(0)
using u64 = unsigned long long;
__device__ inline u64 gt(){ u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// gt_after(v): store v to shared memory, THEN read the timer. A warp issues in order, so the store
// (which needs v) stalls until the load (and any page fault behind it) completes; only then the timer is read.
// The earlier version (asm input operand only) did not stall: the timer was read right after the load issued.
__device__ inline u64 gt_after(uint32_t v){ __shared__ volatile uint32_t sink; asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"((unsigned)__cvta_generic_to_shared((void*)&sink)), "r"(v) : "memory");
  u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

// one thread touches offs[i] (in 4-byte words) one after the other; records ns per touch and checks the value
__global__ void touch_seq(const volatile uint32_t* p, const u64* offs, int n, u64* ns, u64* bad){
  u64 b = 0;
  for(int i=0;i<n;i++){ u64 t0=gt(); uint32_t v=p[offs[i]]; u64 t1=gt_after(v); ns[i]=t1-t0; b += (v != (uint32_t)(offs[i]*2654435761u)); }
  *bad = b;
}
// write via atomicExch: the returned old value forces the write to complete at the page before the timer is read
__global__ void write_one(volatile uint32_t* p, uint32_t v, u64* ns){ u64 t0=gt(); uint32_t old=atomicExch((uint32_t*)p, v); u64 t1=gt_after(old); *ns=t1-t0; }
__global__ void read_one(const volatile uint32_t* p, uint32_t expect, u64* ns, u64* bad){ u64 t0=gt(); uint32_t v=*p; u64 t1=gt_after(v); *ns=t1-t0; *bad=(v!=expect); }
__global__ void fillk(uint32_t* p,size_t n){ for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) p[i]=(uint32_t)(i*2654435761u); }
__global__ void sumk(const uint32_t* p,size_t n,u64* bad){ u64 l=0; for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) l+=(p[i]!=(uint32_t)(i*2654435761u)); if(l) atomicAdd(bad,l); }

int OWN=0, FLT=1;
cudaMemLocation loc(int d){ cudaMemLocation l; l.type=cudaMemLocationTypeDevice; l.id=d; return l; }

uint32_t* fresh(size_t bytes){ uint32_t* m; CK(cudaSetDevice(OWN)); CK(cudaMallocManaged(&m,bytes)); CK(cudaMemPrefetchAsync(m,bytes,loc(OWN),0,0));
  fillk<<<1024,256>>>(m,bytes/4); CK(cudaDeviceSynchronize()); return m; }

void stats(const char* name, std::vector<u64> v){
  std::sort(v.begin(),v.end()); size_t n=v.size(); double s=0; for(auto x:v) s+=x;
  printf("  %-44s n=%-5zu min=%7.2f p50=%7.2f p90=%7.2f p99=%7.2f max=%8.2f avg=%7.2f us\n", name, n,
    v[0]/1e3, v[n/2]/1e3, v[n*9/10]/1e3, v[std::min(n-1,n*99/100)]/1e3, v[n-1]/1e3, s/n/1e3);
}

std::vector<u64> run_touch(uint32_t* m, const std::vector<u64>& offs, u64* badout){
  int n=offs.size(); u64 *d_off,*d_ns,*d_bad; CK(cudaSetDevice(FLT));
  CK(cudaMalloc(&d_off,n*8)); CK(cudaMalloc(&d_ns,n*8)); CK(cudaMalloc(&d_bad,8));
  CK(cudaMemcpy(d_off,offs.data(),n*8,cudaMemcpyHostToDevice));
  touch_seq<<<1,1>>>(m,d_off,n,d_ns,d_bad); CK(cudaDeviceSynchronize());
  std::vector<u64> ns(n); CK(cudaMemcpy(ns.data(),d_ns,n*8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(badout,d_bad,8,cudaMemcpyDeviceToHost));
  cudaFree(d_off); cudaFree(d_ns); cudaFree(d_bad); return ns;
}

int main(int argc,char**argv){
  if(argc>2){ OWN=atoi(argv[1]); FLT=atoi(argv[2]); }
  printf("UVM fault metrics: data resident on GPU%d, touched from GPU%d\n", OWN, FLT);
  const u64 R2M = (2ull<<20)/4, P4K = 4096/4, P64K = 65536/4;  // in words
  u64 bad;

  { // E1
    size_t B=1ull<<30; uint32_t* m=fresh(B); std::vector<u64> offs; for(u64 r=0;r<B/4;r+=R2M) offs.push_back(r);
    auto ns=run_touch(m,offs,&bad); printf("E1 first touch, 1 per 2 MiB region (cold)        bad=%llu\n",bad);
    stats("cold fault",ns);
    std::vector<u64> warm=offs; auto ns2=run_touch(m,warm,&bad); stats("same addresses again (now local)",ns2);
    cudaFree(m);
  }
  { // E2
    size_t B=64ull<<20; uint32_t* m=fresh(B);
    printf("E2 granularity: fault at offset 0 of a 2 MiB region, then touch further offsets in the same region\n");
    std::vector<u64> offs={0}; for(u64 o=P4K;o<R2M;o*=2) offs.push_back(o); offs.push_back(R2M-1);
    offs.push_back(R2M); // next region (cold)
    auto ns=run_touch(m,offs,&bad);
    for(size_t i=0;i<offs.size();i++) printf("    offset %8llu KiB : %8.2f us%s\n", offs[i]*4/1024, ns[i]/1e3, offs[i]==R2M?"  (next 2 MiB region)":"");
    cudaFree(m);
  }
  { // E3
    size_t B=1ull<<30; uint32_t* m=fresh(B); std::vector<u64> offs; srand(7);
    for(int i=0;i<2000;i++) offs.push_back(((u64)rand()*P4K) % (B/4));
    auto ns=run_touch(m,offs,&bad); printf("E3 2000 random 4 KiB-aligned touches over 1 GiB    bad=%llu\n",bad); stats("random touch",ns);
    std::vector<u64> cold; for(size_t i=0;i<ns.size();i++) if(ns[i]>3000) cold.push_back(ns[i]);
    printf("    touches > 3 us (faults): %zu of %zu\n", cold.size(), ns.size()); if(!cold.empty()) stats("  only the faulting touches",cold);
    cudaFree(m);
  }
  { // E4
    uint32_t* m=fresh(1<<21); u64 *ns0,*ns1,h; std::vector<u64> w0,w1; int N=500;
    CK(cudaSetDevice(OWN)); CK(cudaMalloc(&ns0,8)); CK(cudaSetDevice(FLT)); CK(cudaMalloc(&ns1,8));
    for(int i=0;i<N;i++){
      CK(cudaSetDevice(OWN)); write_one<<<1,1>>>(m,2*i,ns0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&h,ns0,8,cudaMemcpyDeviceToHost)); w0.push_back(h);
      CK(cudaSetDevice(FLT)); write_one<<<1,1>>>(m,2*i+1,ns1); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&h,ns1,8,cudaMemcpyDeviceToHost)); w1.push_back(h);
    }
    printf("E4 ping-pong: GPU%d and GPU%d alternately write the same word (%d rounds)\n",OWN,FLT,N);
    stats("write on owner GPU (page comes back)",w0); stats("write on other GPU (page goes over)",w1);
    uint32_t hv; CK(cudaMemcpy(&hv,m,4,cudaMemcpyDefault)); printf("    final value %u (expect %u) %s\n",hv,2*N-1,hv==(uint32_t)(2*N-1)?"ok":"WRONG");
    cudaFree(m); cudaFree(ns0); cudaFree(ns1);
  }
  { // E5
    uint32_t* m=fresh(1<<21); CK(cudaMemAdvise(m,1<<21,cudaMemAdviseSetReadMostly,loc(FLT)));
    u64 *nsw,*nsr,*b,h,hb; std::vector<u64> rd_dup, rd_inv, wr; int N=300;
    CK(cudaSetDevice(OWN)); CK(cudaMalloc(&nsw,8)); CK(cudaSetDevice(FLT)); CK(cudaMalloc(&nsr,8)); CK(cudaMalloc(&b,8));
    u64 badsum=0;
    for(int i=0;i<N;i++){
      CK(cudaSetDevice(OWN)); write_one<<<1,1>>>(m,1000+i,nsw); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&h,nsw,8,cudaMemcpyDeviceToHost)); wr.push_back(h);
      CK(cudaSetDevice(FLT)); read_one<<<1,1>>>(m,1000+i,nsr,b); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&h,nsr,8,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&hb,b,8,cudaMemcpyDeviceToHost)); rd_inv.push_back(h); badsum+=hb;
      read_one<<<1,1>>>(m,1000+i,nsr,b); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&h,nsr,8,cudaMemcpyDeviceToHost)); rd_dup.push_back(h);
    }
    printf("E5 read-mostly: owner writes (invalidates the copy), then GPU%d reads twice (%d rounds)  bad=%llu\n",FLT,N,badsum);
    stats("owner write (collapse duplicates)",wr); stats("1st read after write (re-duplicate)",rd_inv); stats("2nd read (local duplicate)",rd_dup);
    cudaFree(m); cudaFree(nsw); cudaFree(nsr); cudaFree(b);
  }
  { // E6 + E7
    printf("E6/E7 prefetch time and bulk read throughput (512 threads x 1024 blocks) vs size\n");
    printf("    %10s %14s %14s %16s %16s\n","size","prefetch_ms","prefetch_GB/s","fault-read GB/s","after-pf GB/s");
    for(size_t B : {4096ul, 65536ul, 2ul<<20, 32ul<<20, 256ul<<20, 1ul<<30}){
      u64* d_bad; CK(cudaSetDevice(FLT)); CK(cudaMalloc(&d_bad,8)); CK(cudaMemset(d_bad,0,8));
      uint32_t* m=fresh(B); CK(cudaSetDevice(FLT));
      auto t=std::chrono::steady_clock::now(); sumk<<<1024,512>>>(m,B/4,d_bad); CK(cudaDeviceSynchronize());
      double tf=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count(); cudaFree(m);
      m=fresh(B); CK(cudaSetDevice(FLT));
      t=std::chrono::steady_clock::now(); CK(cudaMemPrefetchAsync(m,B,loc(FLT),0,0)); CK(cudaDeviceSynchronize());
      double tp=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
      t=std::chrono::steady_clock::now(); sumk<<<1024,512>>>(m,B/4,d_bad); CK(cudaDeviceSynchronize());
      double tl=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
      u64 hb; CK(cudaMemcpy(&hb,d_bad,8,cudaMemcpyDeviceToHost));
      printf("    %10zu %14.3f %14.2f %16.2f %16.2f %s\n",B,tp*1e3,B/tp/1e9,B/tf/1e9,B/(tp+tl)/1e9,hb?"BAD":"");
      cudaFree(m); cudaFree(d_bad);
    }
  }
  { // E8
    printf("E8 reference: host-issued cudaMemcpyPeerAsync GPU%d->GPU%d (copy engine, no UVM), event-timed, 200 reps\n",OWN,FLT);
    void *s,*d; CK(cudaSetDevice(OWN)); CK(cudaMalloc(&s,1<<24)); CK(cudaSetDevice(FLT)); CK(cudaMalloc(&d,1<<24));
    cudaStream_t st; CK(cudaStreamCreate(&st)); cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for(size_t B: {4ul,1024ul,65536ul,1ul<<20,16ul<<20}){
      std::vector<u64> v; for(int i=0;i<200;i++){ auto t=std::chrono::steady_clock::now(); CK(cudaMemcpyPeerAsync(d,FLT,s,OWN,B,st)); CK(cudaStreamSynchronize(st));
        v.push_back((u64)(std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()*1e9)); }
      char nm[64]; snprintf(nm,64,"memcpyPeerAsync %zu B (host wall, incl. launch)",B); stats(nm,v);
    }
  }
  return 0;
}
