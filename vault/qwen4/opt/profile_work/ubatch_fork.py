import numpy as np, pickle, collections, sqlite3
from common import *
d=np.load('fork.npz'); S=pickle.load(open('fork.npz.strings.pkl','rb'))
k=d['k']; m=d['m']; r=d['r']; sy=np.load('fork_sync.npz')['sy']
MAIN=308170330752895
c=sqlite3.connect('$MODELS_DIR/qwen4/nsys/fork_gen_121k.sqlite')
st2dev={s:{1:0,2:1}[cx] for s,cx in c.execute('select streamId,contextId from TARGET_INFO_CUDA_STREAM')}
corr={int(x[4]):(st2dev.get(int(x[2]),-1),int(x[3])) for x in sy}
a,z=4_259_000_000,30_606_500_000
segs={}
for dev in (0,1):
    kk=k[(k[:,2]==dev)&(k[:,0]>=a)&(k[:,0]<z)]
    u=union(kk[:,:2])
    g=u[1:,0]-u[:-1,1]
    br=np.nonzero(g>3_000_000)[0]
    st=np.concatenate([[u[0,0]],u[br+1,0]]); en=np.concatenate([u[br,1],[u[-1,1]]])
    busy=[]
    for s_,e_ in zip(st,en):
        busy.append(total(clip(u,s_,e_)))
    segs[dev]=np.stack([st,en,np.array(busy)],1)
    print('dev',dev,'segments',len(st))
s0,s1=segs[0],segs[1]
# pair: GPU1 segment i follows GPU0 segment i
rows=[]
j=0
for i in range(len(s0)):
    while j<len(s1) and s1[j,0]<s0[i,1]: j+=1
    if j>=len(s1): break
    nxt0=s0[i+1,0] if i+1<len(s0) else None
    rows.append((s0[i,0],s0[i,1],s0[i,2],s1[j,0],s1[j,1],s1[j,2],nxt0))
rows=np.array([[x if x is not None else -1 for x in r_] for r_ in rows],dtype=np.int64)
print('paired',len(rows))
# host categories
rr=r[r[:,2]==MAIN]; keep=[];ce=-1
for x in rr:
    if x[0]<ce: continue
    keep.append(x); ce=x[1]
rr=np.array(keep)
def hcat(x):
    n=S[x[4]]
    if n.startswith('cudaStreamSynchronize'): return 'sync'
    if n.startswith('cudaEventSynchronize'): return 'eventsync'
    if 'Memcpy' in n: return 'memcpy'
    if 'Launch' in n: return 'launch'
    return 'otherapi'
hc=np.array([hcat(x) for x in rr]); api=union(rr[:,:2])
H={h:union(rr[hc==h][:,:2]) for h in set(hc)}
def hostbreak(iv):
    iv=np.array(iv,dtype=np.int64).reshape(-1,2); iv=iv[iv[:,1]>iv[:,0]]
    o={h:overlap_per_interval(iv,H[h]) for h in H}
    o['cpu']=(iv[:,1]-iv[:,0])-overlap_per_interval(iv,api)
    return o
ms=lambda x:x/1e6
R=rows
g0span=R[:,1]-R[:,0]; g0busy=R[:,2]; hand=R[:,3]-R[:,1]; g1span=R[:,4]-R[:,3]; g1busy=R[:,5]
valid=R[:,6]>0
cyc=np.where(valid,R[:,6]-R[:,0],0); g0idle=np.where(valid,R[:,6]-R[:,1],0)
# restart: from GPU1 start to next GPU0 start
restart=np.where(valid,R[:,6]-R[:,3],0)
ovl=np.where(valid,np.maximum(0,np.minimum(R[:,4],np.where(valid,R[:,6]+10**12,0))-R[:,6]),0)
def stat(name,x,sel=None):
    x=x[sel] if sel is not None else x
    print('|%s|%.2f|%.2f|%.2f|%.2f|'%(name,ms(np.median(x)),ms(x.mean()),ms(np.percentile(x,10)),ms(np.percentile(x,90))))
# classify ubatches inside a 2048 batch vs batch boundary: use gap> 25ms
bb=g0idle>25_000_000
print('ubatches with GPU0 idle >25ms (batch boundaries):',bb.sum())
sel=valid&~bb
print('\n|metric (ms, steady ubatches n=%d)|median|mean|p10|p90|'%sel.sum()); print('|-|-|-|-|-|')
for nm,x in [('cycle GPU0 start->next GPU0 start',cyc),('GPU0 span',g0span),('GPU0 kernel busy',g0busy),('handoff GPU0 end->GPU1 first kernel',hand),('GPU1 span',g1span),('GPU1 kernel busy',g1busy),('GPU0 idle (end->next start)',g0idle),('GPU1 start->next GPU0 start',restart),('overlap GPU1(i) with GPU0(i+1)',ovl)]:
    stat(nm,x,sel)
print('\n|metric (ms, batch-boundary ubatches n=%d)|median|mean|p10|p90|'%(valid&bb).sum()); print('|-|-|-|-|-|')
for nm,x in [('cycle',cyc),('GPU0 busy',g0busy),('handoff',hand),('GPU1 busy',g1busy),('GPU0 idle',g0idle)]:
    stat(nm,x,valid&bb)
# host breakdown for handoff windows and GPU0-idle windows
for nm,iv in [('handoff [GPU0 end, GPU1 start]',np.stack([R[sel,1],R[sel,3]],1)),('[GPU1 start, next GPU0 start]',np.stack([R[sel,3],R[sel,6]],1)),('GPU0 busy span',np.stack([R[sel,0],R[sel,1]],1)),('batch-boundary GPU0 idle',np.stack([R[valid&bb,1],R[valid&bb,6]],1))]:
    o=hostbreak(iv); tot=(iv[:,1]-iv[:,0]).sum()
    iv=iv[iv[:,1]>iv[:,0]]; o=hostbreak(iv); tot=(iv[:,1]-iv[:,0]).sum(); print('\nhost during %s: mean %.2f ms/ubatch (n=%d)'%(nm,ms(tot/len(iv)),len(iv)))
    for h,v in sorted(o.items(),key=lambda t:-t[1].sum()): print('  %-10s %.2f ms/ubatch (%.0f%%)'%(h,ms(v.sum()/len(iv)),100*v.sum()/tot))
# copies per ubatch in handoff
for ck,dv,nm in [(2,0,'D2H GPU0'),(1,1,'H2D GPU1'),(10,0,'P2P ->GPU0')]:
    mm=m[(m[:,5]==ck)&(m[:,2]==dv)&(m[:,0]>=a)&(m[:,0]<z)]
    print('%s: %.2f ms/ubatch, %.1f MB/ubatch, n=%.1f/ubatch'%(nm,ms((mm[:,1]-mm[:,0]).sum()/len(R)),mm[:,4].sum()/len(R)/1e6,len(mm)/len(R)))
# position dependence
for lo,hi in [(0,50),(200,250),(400,464)]:
    s=np.zeros(len(R),bool); s[lo:hi]=True; s&=sel
    print('ubatch %d-%d: cycle %.2f GPU0 busy %.2f GPU1 busy %.2f handoff %.2f GPU0 idle %.2f'%(lo,hi,ms(cyc[s].mean()),ms(g0busy[s].mean()),ms(g1busy[s].mean()),ms(hand[s].mean()),ms(g0idle[s].mean())))
# event syncs
rr2=r[(r[:,0]>=a)&(r[:,0]<z)]
es=rr2[[S[x[4]].startswith('cudaEventSynchronize') for x in rr2]]
d_=es[:,1]-es[:,0]
print('\nEventSync: n=%d total %.3f s, >1ms: %d totalling %.3f s'%(len(es),d_.sum()/1e9,(d_>1e6).sum(),d_[d_>1e6].sum()/1e9))
bigs=es[d_>1e6]
# which segments are they in: relative to GPU0 idle windows at batch boundaries
inbb=0
for x in bigs:
    i=np.searchsorted(R[:,1],x[0])-1
    if i>=0 and valid[i] and bb[i] and R[i,1]<=x[0]<R[i,6]: inbb+=1
print('big EventSyncs inside batch-boundary GPU0-idle windows:',inbb,'of',len(bigs))
# GPU1 activity during big eventsync
U1=union(k[(k[:,2]==1)&(k[:,0]>=a)&(k[:,0]<z)][:,:2])
print('GPU1 busy fraction during big EventSyncs: %.2f'%(overlap_per_interval(bigs[:,:2],U1).sum()/d_[d_>1e6].sum()))
# --- launch blocking analysis in windows
isl=np.array([('Launch' in S[x]) and S[x].startswith('cuda') for x in rr[:,4]])
L=rr[isl]; du=L[:,1]-L[:,0]
slow=union(L[du>20000][:,:2]); fast=union(L[du<=20000][:,:2])
for nm,iv in [('GPU0 busy span',np.stack([R[sel,0],R[sel,1]],1)),('[GPU1 start,next GPU0 start]',np.stack([R[sel,3],R[sel,6]],1)),('handoff',np.stack([R[sel,1],R[sel,3]],1))]:
    print('%s: slow(>20us) launch %.2f ms/ubatch, fast launch %.2f ms/ubatch'%(nm,overlap_per_interval(iv,slow).sum()/len(iv)/1e6,overlap_per_interval(iv,fast).sum()/len(iv)/1e6))
    # count launches in window
    cnt=np.searchsorted(L[:,0],iv[:,1])-np.searchsorted(L[:,0],iv[:,0])
    print('   launches per window: %.0f'%cnt.mean())
# --- CPU samples in windows
import re
samples=pickle.load(open('fork_samples.pkl','rb'))
SKIP=('libcuda.so','kallsyms','vdso','libc.so','libcupti','Unknown','Broken','libpthread','libstdc++','ld-linux')
def sfunc(stack):
    fs=[f for f,mo in stack]
    if any('dequantize_row_iq4' in f or 'ggml_compute_forward_get_rows' in f for f in fs): return 'CPU get_rows PLE'
    for f,mo in stack:
        if any(s in mo for s in SKIP) or f.startswith('0x'): continue
        f=re.sub(r'\(.*$','',f); f=re.sub(r'^(void|bool|int|static|float) ','',f); f=re.sub(r'<.*>','<>',f); return f[:70]
    return '[unresolved]'
mst=np.array([t for t,tid,_ in samples if tid==MAIN]); msf=np.array([sfunc(s_) for t,tid,s_ in samples if tid==MAIN])
def inu(t,u):
    idx=np.searchsorted(u[:,0],t,side='right')-1; return (idx>=0)&(t<u[np.maximum(idx,0),1])
for nm,iv in [('handoff',np.stack([R[sel,1],R[sel,3]],1)),('GPU1-enqueue window',np.stack([R[sel,3],R[sel,6]],1)),('batch-boundary idle',np.stack([R[valid&bb,1],R[valid&bb,6]],1))]:
    iv=iv[iv[:,1]>iv[:,0]]; u=union(iv[np.argsort(iv[:,0])])
    s=inu(mst,u); c=collections.Counter(msf[s])
    print('\nsamples in %s: %d'%(nm,s.sum())); print(' ', '; '.join('%s %d'%(f,v) for f,v in c.most_common(14)))
