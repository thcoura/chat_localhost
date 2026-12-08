import numpy as np, pickle, collections, sys
sys.path.insert(0,'$MODELS_DIR/qwen4/opt/profile_work')
from common import *
d=np.load('prod.npz'); S=pickle.load(open('prod.npz.strings.pkl','rb'))
k=d['k']; m=d['m']; r=d['r']
A=13422459767; MAIN=311979866308217
rows,good,starts=pickle.load(open('steps.pkl','rb'))
G=pickle.load(open('gaps.pkl','rb'))
rr=r[(r[:,2]==MAIN)&(r[:,0]>=A-50_000_000)]
keep=[];ce=-1
for x in rr:
    if x[0]<ce: continue
    keep.append(x); ce=x[1]
rr=np.array(keep); nm=[S[x[4]].split('_v')[0] for x in rr]
by=collections.defaultdict(list)
for g in G: by[g[2]].append(g)
n=len(good)
for c in ['B passagem GPU0->GPU1','D fim alvo -> MTP process','F g92 -> draft','H draft -> passo seguinte']:
    acc=collections.Counter()
    for t0,t1,_,_ in by[c]:
        j0=np.searchsorted(rr[:,1],t0); j1=np.searchsorted(rr[:,0],t1)
        cur=t0; first=True; lastlaunch=None
        for j in range(j0,j1):
            a,b=max(rr[j,0],t0),min(rr[j,1],t1)
            if rr[j,0]>cur: acc['CPU']+=rr[j,0]-cur
            q=nm[j]
            if first and rr[j,0]<=t0 and q=='cudaStreamSynchronize': acc['cauda da espera (sync que cobre o início)']+=b-a
            elif q=='cudaStreamSynchronize': acc['sync curtos (cópias de entrada etc.)']+=b-a
            elif q=='cudaGraphLaunch': acc['cudaGraphLaunch (API)']+=b-a; lastlaunch=lastlaunch or rr[j,0]
            elif 'Memcpy' in q: acc['cudaMemcpy*Async (API)']+=b-a
            else: acc['outras API']+=b-a
            first=False; cur=max(cur,rr[j,1])
        if cur<t1: acc['latência launch→1º kernel / CPU final']+=t1-cur
    tot=sum((g[1]-g[0]) for g in by[c])
    print('\n==',c,'%.3f ms/passo'%(tot/n/1e6))
    for kk,v in acc.most_common(): print('   %-45s %.3f'%(kk,v/n/1e6))
# host CPU time outside API per step and how much overlaps GPU busy
kd=k[k[:,0]>=A-1000]; kd=kd[np.argsort(kd[:,0])]; uk=union(kd[:,:2]); api=union(rr[:,:2])
cpu=0; cpu_idle=0
for x in good:
    nonapi=complement(api,x[1],x[2]); cpu+=total(nonapi)
    gi=complement(uk,x[1],x[2]); cpu_idle+=total(intersect(nonapi,gi))
print('\nhost fora da API por passo %.3f ms, dos quais com as duas GPUs paradas %.3f'%(cpu/n/1e6,cpu_idle/n/1e6))
syn=0
for x in good:
    w=rr[(rr[:,0]>=x[1])&(rr[:,0]<x[2])]
    syn+=sum(b-a for a,b,_,_,nid in w if S[nid].startswith('cudaStreamSync'))
print('sync por passo %.3f ms'%(syn/n/1e6))
