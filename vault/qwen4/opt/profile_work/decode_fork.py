import numpy as np, pickle, collections
from common import *
d=np.load('fork.npz'); S=pickle.load(open('fork.npz.strings.pkl','rb'))
k=d['k']; m=d['m']; r=d['r']
MAIN=308170330752895
kd=k[k[:,0]>31_000_000_000]
a=int(kd[0,0]); z=int(kd[:,1].max())
MTP={50,98}
k0=kd[kd[:,2]==0]; k1=kd[kd[:,2]==1]
u0=union(k0[:,:2]); g=u0[1:,0]-u0[:-1,1]; br=np.nonzero(g>1_000_000)[0]
st=np.concatenate([[u0[0,0]],u0[br+1,0]]); en=np.concatenate([u0[br,1],[u0[-1,1]]])
print('GPU0 step segments',len(st))
rows=[]
for i in range(len(st)-1):
    s,e,nx=st[i],en[i],st[i+1]
    b0=total(clip(u0,s,e))
    w=k1[(k1[:,0]>=e)&(k1[:,0]<nx)]
    tg=w[~np.isin(w[:,8],list(MTP))]; mt=w[np.isin(w[:,8],list(MTP))]
    if len(tg)==0: continue
    t2=tg[0,0]; t3=tg[:,1].max(); b1=total(union(tg[:,:2]))
    if len(mt):
        m98=mt[mt[:,8]==98]; m50=mt[mt[:,8]==50]
        bm=total(union(mt[:,:2])); t4=mt[0,0]; t7=mt[:,1].max()
    else: bm=0; t4=t7=t3
    rows.append((s,e,b0,t2,t3,b1,t4,t7,bm,nx,len(mt)>0))
R=np.array(rows,dtype=np.int64); n=len(R)
print('steps',n,'with MTP',R[:,10].sum())
f=lambda x:x/1e6
cyc=R[:,9]-R[:,0]
items=[('GPU0 target span',R[:,1]-R[:,0]),('GPU0 target kernel busy',R[:,2]),('handoff GPU0 end -> GPU1 start',R[:,3]-R[:,1]),('GPU1 target span',R[:,4]-R[:,3]),('GPU1 target kernel busy',R[:,5]),
 ('GPU1 target end -> first MTP kernel (logits D2H, sampling, MTP inputs)',R[:,6]-R[:,4]),('MTP span on GPU1 (both graphs, incl. gap between)',R[:,7]-R[:,6]),('MTP kernel busy',R[:,8]),('MTP end -> next GPU0 start',R[:,9]-R[:,7]),('step cycle',cyc)]
print('|segment (ms per target step)|median|mean|share of cycle (mean)|'); print('|-|-|-|-|')
for nm,x in items: print('|%s|%.3f|%.3f|%.1f%%|'%(nm,f(np.median(x)),f(x.mean()),100*x.mean()/cyc.mean()))
print('sum steps %.3f s of window %.3f s; tokens 256 -> %.2f tok/step'%(cyc.sum()/1e9,(z-a)/1e9,256/n))
# host breakdown in each phase of the step
rr=r[(r[:,2]==MAIN)]; keep=[];ce=-1
for x in rr:
    if x[0]<ce: continue
    keep.append(x); ce=x[1]
rr=np.array(keep)
def hcat(x):
    nm=S[x[4]]
    if nm.startswith('cudaStreamSynchronize'): return 'sync'
    if nm.startswith('cudaEventSynchronize'): return 'eventsync'
    if 'Memcpy' in nm: return 'memcpy'
    if 'Launch' in nm: return 'launch'
    if 'Graph' in nm: return 'graph mgmt'
    return 'otherapi'
hc=np.array([hcat(x) for x in rr]); api=union(rr[:,:2]); H={h:union(rr[hc==h][:,:2]) for h in set(hc)}
for nm,iv in [('handoff GPU0->GPU1',np.stack([R[:,1],R[:,3]],1)),('target end -> MTP start',np.stack([R[:,4],R[:,6]],1)),('MTP span',np.stack([R[:,6],R[:,7]],1)),('MTP end -> next GPU0',np.stack([R[:,7],R[:,9]],1))]:
    tot=(iv[:,1]-iv[:,0]).sum(); o={h:overlap_per_interval(iv,H[h]).sum() for h in H}; o['cpu']=tot-overlap_per_interval(iv,api).sum()
    print('host during %s (%.3f ms/step):'%(nm,f(tot/n)),', '.join('%s %.3f'%(h,f(v/n)) for h,v in sorted(o.items(),key=lambda t:-t[1]) if v>0))
# copies per step
for ck,dv,nm in [(2,1,'D2H GPU1'),(1,1,'H2D GPU1'),(2,0,'D2H GPU0'),(1,0,'H2D GPU0'),(10,0,'P2P->GPU0')]:
    mm=m[(m[:,5]==ck)&(m[:,2]==dv)&(m[:,0]>=a)&(m[:,0]<z)]
    print('%s: n %.1f/step, %.3f ms/step, %.2f MB/step'%(nm,len(mm)/n,f((mm[:,1]-mm[:,0]).sum()/n),mm[:,4].sum()/n/1e6))
# MTP graph stats
for gid in (98,50):
    x=kd[kd[:,8]==gid]; print('graph',gid,'kernels',len(x),'busy %.1f ms'%(total(union(x[:,:2]))/1e6))
# prompt-eval part (eager, graph 0) at start
x=kd[kd[:,8]==0]; print('eager kernels (graph 0):',len(x),'span %.3f-%.3f'%((x[0,0]-a)/1e6,(x[:,1].max()-a)/1e6))
print('first step start offset ms', (R[0,0]-a)/1e6)
