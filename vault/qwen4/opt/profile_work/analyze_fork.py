import numpy as np, pickle, collections, sqlite3, re, json, sys
from common import *
DB='$MODELS_DIR/qwen4/nsys/fork_gen_121k.sqlite'
d=np.load('fork.npz'); S=pickle.load(open('fork.npz.strings.pkl','rb'))
k=d['k']; m=d['m']; r=d['r']; sy=np.load('fork_sync.npz')['sy']
MAIN=308170330752895
c=sqlite3.connect(DB)
ctx2dev={1:0,2:1}
st2dev={s:ctx2dev[cx] for s,cx in c.execute('select streamId,contextId from TARGET_INFO_CUDA_STREAM')}
corr2syncdev={int(x[4]):st2dev.get(int(x[2]),-1) for x in sy if x[3]==3}
# phases
PRE=(4_259_000_000,30_606_500_000)
k_dec=k[k[:,0]>31_000_000_000]
DEC=(int(k_dec[0,0]),int(k_dec[:,1].max()))
PH={'prefill':PRE,'decode':DEC}
catname={i:cat(S[i]) for i in np.unique(k[:,4])}
out={}
def P(*a): print(*a)
# ---------- host state intervals (top level) ----------
rr=r[r[:,2]==MAIN]
names={i:S[i] for i in np.unique(rr[:,4])}
keep=[]; cur_end=-1
for x in rr:
    if x[0]<cur_end: continue
    keep.append(x); cur_end=x[1]
rr=np.array(keep)
def hcat(x):
    n=names[x[4]]
    if n.startswith('cudaStreamSynchronize'):
        dv=corr2syncdev.get(int(x[3]),-1); return 'StreamSync(wait GPU%d)'%dv if dv>=0 else 'StreamSync(?)'
    if n.startswith('cudaEventSynchronize'): return 'EventSync'
    if 'Memcpy' in n: return 'cudaMemcpy*'
    if 'Launch' in n: return 'kernel/graph launch'
    if 'Graph' in n or 'Capture' in n: return 'graph mgmt (instantiate/update)'
    if 'Malloc' in n or 'Free' in n or 'HostRegister' in n or 'Library' in n: return 'alloc/free/register'
    return 'other CUDA API'
hc=np.array([hcat(x) for x in rr])
HCATS=sorted(set(hc))
hiv={h:rr[hc==h][:,:2] for h in HCATS}
api_union=union(rr[:,:2])
# ---------- samples ----------
samples=pickle.load(open('fork_samples.pkl','rb'))
SKIP=('libcuda.so','kallsyms','vdso','libc.so','libcupti','Unknown','Broken','libpthread','libstdc++','ld-linux')
def sfunc(stack):
    fs=[f for f,mo in stack]
    if any('dequantize_row_iq4' in f or 'ggml_compute_forward_get_rows' in f for f in fs): return 'CPU get_rows PLE (per_layer_token_embd)'
    for f,mo in stack:
        if any(s in mo for s in SKIP) or f.startswith('0x'): continue
        f=re.sub(r'\(.*$','',f); f=re.sub(r'^(void|bool|int|static|float) ','',f); f=re.sub(r'<.*>','<>',f)
        return f[:80]
    return '[unresolved: '+(stack[0][1].split('/')[-1] if stack else '?')+']'
ms=[(t,sfunc(stk)) for t,tid,stk in samples if tid==MAIN]
mst=np.array([t for t,_ in ms],dtype=np.int64); msf=np.array([f for _,f in ms])
def in_union(t,u):
    idx=np.searchsorted(u[:,0],t,side='right')-1
    return (idx>=0)&(t<u[np.maximum(idx,0),1])
ms_inapi=in_union(mst,api_union)
pool=[(t,sfunc(stk)) for t,tid,stk in samples if 308170330753105<=tid<=308170330753111]
# ---------- per phase ----------
for ph,(a,z) in PH.items():
    W=z-a
    P('\n\n## PHASE',ph,'window %.4f-%.4f s = %.3f s'%(a/1e9,z/1e9,W/1e9))
    U={};UC={}
    for dev in (0,1):
        kk=k[(k[:,2]==dev)&(k[:,1]>a)&(k[:,0]<z)]
        U[dev]=clip(union(kk[:,:2]),a,z)
        mm=m[(m[:,2]==dev)&(m[:,1]>a)&(m[:,0]<z)]
        UC[dev]=clip(union(np.sort(np.concatenate([kk[:,:2],mm[:,:2]]),axis=0)),a,z)
    P('\n### busy');P('|GPU|kernel busy s|%|kernel+copy busy s|%|idle s|%|')
    for dev in (0,1):
        b=total(U[dev]); bc=total(UC[dev]); P('|%d|%.3f|%.1f|%.3f|%.1f|%.3f|%.1f|'%(dev,b/1e9,100*b/W,bc/1e9,100*bc/W,(W-b)/1e9,100*(W-b)/W))
    both=total(intersect(U[0],U[1])); b0=total(U[0]); b1=total(U[1])
    anyb=b0+b1-both
    P('\n### concurrency');P('|state|s|%|')
    for nm,v in [('both busy',both),('only GPU0',b0-both),('only GPU1',b1-both),('none busy',W-anyb)]: P('|%s|%.3f|%.1f|'%(nm,v/1e9,100*v/W))
    # top kernels
    P('\n### kernel categories (sum of kernel durations)')
    for dev in (0,1):
        kk=k[(k[:,2]==dev)&(k[:,0]>=a)&(k[:,0]<z)]
        cc=collections.Counter(); cn=collections.Counter()
        for x in kk: cc[catname[x[4]]]+=x[1]-x[0]; cn[catname[x[4]]]+=1
        tot=sum(cc.values())
        P('GPU%d: sum %.3f s, %d kernels'%(dev,tot/1e9,len(kk)))
        P('|category|s|% of GPU kernel time|count|mean us|')
        for nm,v in cc.most_common(16): P('|%s|%.3f|%.1f|%d|%.1f|'%(nm,v/1e9,100*v/tot,cn[nm],v/cn[nm]/1e3))
    # gaps
    for dev in (0,1):
        kk=k[(k[:,2]==dev)&(k[:,1]>a)&(k[:,0]<z)]
        G=complement(U[dev],a,z); gl=G[:,1]-G[:,0]; idle=gl.sum()
        P('\n### GPU%d idle gaps: %d gaps, %.3f s'%(dev,len(G),idle/1e9))
        bins=[0,5e3,20e3,100e3,1e6,5e6,20e6,1e12]; lab=['<5us','5-20us','20-100us','0.1-1ms','1-5ms','5-20ms','>20ms']
        P('|gap class|count|total s|% of idle|% of window|')
        for i in range(len(lab)):
            s=(gl>=bins[i])&(gl<bins[i+1]); P('|%s|%d|%.3f|%.1f|%.1f|'%(lab[i],s.sum(),gl[s].sum()/1e9,100*gl[s].sum()/idle,100*gl[s].sum()/W))
        # host state during gaps
        ov={h:overlap_per_interval(G,union(hiv[h])) for h in HCATS}
        apiov=overlap_per_interval(G,api_union)
        cpu=gl-apiov
        P('\nhost thread state during GPU%d idle (time-weighted):'%dev)
        P('|host state|s|% of idle|')
        rows=[(h,ov[h].sum()) for h in HCATS]+[('CPU code (no CUDA API)',cpu.sum())]
        for h,v in sorted(rows,key=lambda t:-t[1]):
            if v>0: P('|%s|%.3f|%.1f|'%(h,v/1e9,100*v/idle))
        # same restricted to big gaps
        big=gl>=100e3
        P('\nhost state during GPU%d gaps >=100us (%.3f s):'%(dev,gl[big].sum()/1e9))
        P('|host state|s|% of these gaps|')
        rows=[(h,ov[h][big].sum()) for h in HCATS]+[('CPU code (no CUDA API)',cpu[big].sum())]
        for h,v in sorted(rows,key=lambda t:-t[1]):
            if v>0: P('|%s|%.3f|%.1f|'%(h,v/1e9,100*v/gl[big].sum()))
        # other GPU busy during gaps
        o=dev^1; oth=overlap_per_interval(G,U[o])
        P('\nother GPU%d busy during GPU%d idle: %.3f s (%.1f%%)'%(o,dev,oth.sum()/1e9,100*oth.sum()/idle))
        # copies during gaps
        for ck,nm in [(1,'H2D'),(2,'D2H'),(10,'P2P'),(8,'D2D')]:
            for cd in (0,1):
                mm=m[(m[:,5]==ck)&(m[:,2]==cd)&(m[:,1]>a)&(m[:,0]<z)]
                if len(mm)==0: continue
                v=overlap_per_interval(G,union(mm[:,:2])).sum()
                if v>1e6: P('  copy %s on GPU%d engine overlapping GPU%d idle: %.3f s'%(nm,cd,dev,v/1e9))
        # prev/next pairs for gaps >=20us
        ends=kk[:,1]; order=np.argsort(ends); se=ends[order]
        sel=gl>=20e3
        pi=order[np.clip(np.searchsorted(se,G[sel,0],side='right')-1,0,len(se)-1)]
        ni=np.clip(np.searchsorted(kk[:,0],G[sel,1],side='left'),0,len(kk)-1)
        pair=collections.Counter(); pc=collections.Counter()
        for gv,p_,n_ in zip(gl[sel],pi,ni):
            key=(catname[kk[p_,4]],catname[kk[n_,4]]); pair[key]+=gv; pc[key]+=1
        P('\ntop (preceding kernel -> following kernel) for GPU%d gaps >=20us:'%dev)
        P('|preceding|following|count|total s|% of idle|')
        for key,v in pair.most_common(10): P('|%s|%s|%d|%.3f|%.1f|'%(key[0],key[1],pc[key],v/1e9,100*v/idle))
        # CPU samples during gap and not in API
        si=in_union(mst,G)&(~ms_inapi); cnt=collections.Counter(msf[si])
        sall=in_union(mst,G); cnt2=collections.Counter(msf[sall])
        P('\nmain-thread CPU samples during GPU%d idle: %d (%d outside CUDA API). top functions outside CUDA API:'%(dev,sall.sum(),si.sum()))
        P('|function|samples|% of out-of-API samples|')
        for f,v in cnt.most_common(12): P('|%s|%d|%.1f|'%(f.replace('|','/'),v,100*v/max(si.sum(),1)))
    # none-busy: both idle
    N=complement(union(np.sort(np.concatenate([U[0],U[1]]),axis=0)),a,z); nl=N[:,1]-N[:,0]
    ov={h:overlap_per_interval(N,union(hiv[h])) for h in HCATS}; apiov=overlap_per_interval(N,api_union)
    P('\n### both GPUs idle: %.3f s (%.1f%%), %d intervals; host state:'%(nl.sum()/1e9,100*nl.sum()/W,len(N)))
    P('|host state|s|% of both-idle|')
    rows=[(h,ov[h].sum()) for h in HCATS]+[('CPU code (no CUDA API)',(nl-apiov).sum())]
    for h,v in sorted(rows,key=lambda t:-t[1]):
        if v>0: P('|%s|%.3f|%.1f|'%(h,v/1e9,100*v/nl.sum()))
    si=in_union(mst,N)&(~ms_inapi); cnt=collections.Counter(msf[si])
    P('\nmain-thread samples during both-idle outside CUDA API: %d'%si.sum())
    P('|function|samples|%|')
    for f,v in cnt.most_common(15): P('|%s|%d|%.1f|'%(f.replace('|','/'),v,100*v/max(si.sum(),1)))
    # all main thread samples in the phase
    sp=(mst>=a)&(mst<z); cnt=collections.Counter(msf[sp])
    P('\nall main-thread samples in phase: %d (%.1f%% inside CUDA API)'%(sp.sum(),100*(sp&ms_inapi).sum()/sp.sum()))
    P('|function|samples|%|')
    for f,v in cnt.most_common(15): P('|%s|%d|%.1f|'%(f.replace('|','/'),v,100*v/sp.sum()))
    pp=[f for t,f in pool if a<=t<z]; cnt=collections.Counter(pp)
    P('\nCPU-backend pool threads (7) samples in phase: %d'%len(pp), cnt.most_common(4))
    # host API time totals in phase
    P('\nhost API time in phase:')
    P('|host state|s|% of window|')
    for h in HCATS:
        v=total(clip(union(hiv[h]),a,z))
        if v>1e6: P('|%s|%.3f|%.1f|'%(h,v/1e9,100*v/W))
    v=W-total(clip(api_union,a,z)); P('|CPU code (no CUDA API)|%.3f|%.1f|'%(v/1e9,100*v/W))
